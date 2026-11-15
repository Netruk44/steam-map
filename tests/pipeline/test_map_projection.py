"""Invocation-local graphs, process isolation, durable maps and layout migration."""
import test_paths
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch
import numpy as np
import test_incremental as fixtures
from common import file_sha
from export_map import export,export_state,save_metadata
from map_projection import execution_options,perspectives,build_neighbors


def numeric_worker(job):
    indices=np.load(job['indices'],mmap_mode='c');before=int(indices[0,0]);indices[0,0]=-99
    n=len(np.load(job['profiles'],mmap_mode='r'));time.sleep(.03)
    return job['seed'],np.full((n,2),job['seed'],dtype=np.float32),{'pid':os.getpid(),'original_knn':before}


def failing_worker(job):
    if job['seed']==1:
        time.sleep(.3);raise RuntimeError('worker failed')
    if job['seed']==2:time.sleep(20)
    return numeric_worker(job)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path=self.root/'profiles.npy';np.save(self.path,np.ones((8,4),dtype=np.float32))
        self.options={'workers':1,'threads_per_map':1,'neighbor_threads':1}
    def tearDown(self):self.temp.cleanup()
    def maps(self,seeds,worker=numeric_worker):
        return perspectives(self.path,seeds,neighbors=3,min_dist=.01,epochs=10,init='recursive',
            options=self.options,temporary_parent=self.root,worker=worker)
    def test_graph_built_once_per_invocation_and_private_mappings(self):
        with patch('map_projection.build_neighbors',side_effect=lambda *a:fixtures.fake_neighbors(*a)[:2]) as build:
            first=list(self.maps([0,1,2]));second=list(self.maps([0]))
        self.assertEqual(build.call_count,2)
        self.assertEqual([s for s,_,_ in first],[0,1,2])
        self.assertTrue(all(stats['original_knn']==0 for _,_,stats in first+second))
        self.assertEqual(list(self.root.glob('.umap-invocation-*')),[])
    def test_spawned_maps_have_isolated_arrays_and_keep_membership(self):
        self.options['workers']=2
        with patch('map_projection.build_neighbors',side_effect=lambda *a:fixtures.fake_neighbors(*a)[:2]) as build:
            rows=list(self.maps([0,1,2]))
        self.assertEqual(build.call_count,1)
        self.assertEqual({s for s,_,_ in rows},{0,1,2})
        for seed,xy,stats in rows:
            self.assertEqual(xy.shape,(8,2));self.assertTrue(np.all(xy==seed))
            self.assertNotEqual(stats['pid'],os.getpid());self.assertEqual(stats['original_knn'],0)
        self.assertEqual(list(self.root.glob('.umap-invocation-*')),[])
    def test_failed_worker_stops_siblings_and_removes_invocation_graph(self):
        self.options['workers']=2;started=time.monotonic()
        with patch('map_projection.build_neighbors',side_effect=lambda *a:fixtures.fake_neighbors(*a)[:2]):
            with self.assertRaisesRegex(RuntimeError,'worker failed'):list(self.maps([0,1,2],failing_worker))
        self.assertLess(time.monotonic()-started,15)
        self.assertEqual(list(self.root.glob('.umap-invocation-*')),[])
    def test_empty_pending_and_tiny_maps_do_not_build_neighbors(self):
        with patch('map_projection.build_neighbors',side_effect=AssertionError('No graph')):
            self.assertEqual(list(self.maps([])),[])
            np.save(self.path,np.ones((2,4),dtype=np.float32));rows=list(self.maps([0,1]))
        np.testing.assert_array_equal(rows[0][1],[[0,0],[1,0]])
    def test_thread_and_worker_validation(self):
        with patch('map_projection.os.cpu_count',return_value=30):
            self.assertEqual(execution_options(argparse.Namespace(),3),{'workers':3,'threads_per_map':10,'neighbor_threads':24})
            for kwargs in [{'map_workers':0},{'threads_per_map':0},{'neighbor_threads':31}]:
                with self.assertRaises(ValueError):execution_options(argparse.Namespace(**kwargs),3)
    def test_metadata_reuses_unchanged_files_and_refreshes_changed_content(self):
        path=self.root/'game.json'
        self.assertTrue(save_metadata(path,{'tags':['中文','automation']}));os.utime(path,(10,10))
        self.assertFalse(save_metadata(path,{'tags':['中文','automation']}));self.assertEqual(path.stat().st_mtime,10)
        self.assertTrue(save_metadata(path,{'tags':['new']}));self.assertEqual(json.loads(path.read_text()),{'tags':['new']})
    def test_bad_neighbor_indices_are_rejected(self):
        fake=types.SimpleNamespace(umap_=types.SimpleNamespace(nearest_neighbors=lambda *a,**k:
            (np.full((8,3),-2,dtype=np.int32),np.zeros((8,3),dtype=np.float32),None)))
        with patch.dict('sys.modules',{'umap':fake}),patch('map_projection.cpu_threads',return_value=nullcontext()):
            with self.assertRaisesRegex(ValueError,'Invalid nearest-neighbor'):build_neighbors(np.ones((8,4)),3,1)
    def test_cosine_roundoff_is_clipped_but_large_negatives_are_rejected(self):
        def nearest(*args,**kwargs):return np.zeros((8,3),dtype=np.int32),np.full((8,3),-1e-7,dtype=np.float32),None
        fake=types.SimpleNamespace(umap_=types.SimpleNamespace(nearest_neighbors=nearest))
        with patch.dict('sys.modules',{'umap':fake}),patch('map_projection.cpu_threads',return_value=nullcontext()):
            _,distances=build_neighbors(np.ones((8,4)),3,1)
            self.assertTrue(np.all(distances==0))
            fake.umap_.nearest_neighbors=lambda *a,**k:(np.zeros((8,3),dtype=np.int32),np.full((8,3),-.1),None)
            with self.assertRaises(ValueError):build_neighbors(np.ones((8,4)),3,1)
    def test_legacy_layout_archived_even_with_unchanged_profiles(self):
        (self.root/'data').mkdir();path=self.root/'data/map-seed-0.json';path.write_text('{}')
        (self.root/'data/shared.json').write_text('{}')
        old_config={'version':1,'dimension':4,'seeds':[0],'neighbors':10,'min_dist':.01,'epochs':500,'metric':'cosine','pca':None,'software':{'umap-learn':'0.5.9.post2'}}
        identity={'profiles_sha256':'same','seeds':[0]}
        previous={'identity':identity,'projection_config':old_config,'maps':{'0':{'sha256':file_sha(path)}}}
        config={**old_config,'version':2,'software':{'umap-learn':'0.6.0'}}
        result=export_state(previous,identity,config,self.root)
        self.assertEqual(result['maps'],{});self.assertIn('projection_migration',result)
        archived=list((self.root/'history/same').glob('projection-*/map-seed-0.json'))
        self.assertEqual(len(archived),1);self.assertEqual(archived[0].read_text(),'{}')
        with self.assertRaisesRegex(ValueError,'Projection settings differ'):
            export_state(previous,identity,{**config,'neighbors':100},self.root)


class CheckpointTests(unittest.TestCase):
    setUp=fixtures.IncrementalTests.setUp
    tearDown=fixtures.IncrementalTests.tearDown
    generate=fixtures.IncrementalTests.generate
    segment=fixtures.IncrementalTests.segment
    encode=fixtures.IncrementalTests.encode
    complete=fixtures.IncrementalTests.complete
    edit_source=fixtures.IncrementalTests.edit_source
    def test_interrupted_export_preserves_maps_and_resumes_missing_perspectives(self):
        self.complete();args=argparse.Namespace(run=self.run,output=self.root/'map',seeds=[0,1,2],neighbors=10,min_dist=.01,epochs=10)
        def interrupted(profiles,seeds,**kwargs):
            yield 1,np.zeros((6,2),dtype=np.float32),{'seed':1}
            raise KeyboardInterrupt()
        with patch('export_map.perspectives',side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):export(args)
        old=json.loads((args.output/'export.json').read_text());self.assertEqual(set(old['maps']),{'1'})
        self.assertEqual(json.loads((args.output/'export-progress.json').read_text())['status'],'interrupted')
        def resumed(profiles,seeds,**kwargs):
            self.assertEqual(seeds,[0,2])
            for seed in seeds:yield seed,np.ones((6,2),dtype=np.float32)*seed,{'seed':seed}
        with patch('export_map.perspectives',side_effect=resumed):export(args)
        new=json.loads((args.output/'export.json').read_text());self.assertEqual(set(new['maps']),{'0','1','2'})
        self.assertEqual(old['maps']['1'],new['maps']['1'])
        self.assertEqual(new['status'],'complete')
        # Scheduling controls are execution choices, not geometry pins.
        args.map_workers=1;args.threads_per_map=1
        with patch('map_projection.build_neighbors',side_effect=AssertionError('No pending maps')):export(args)
        cached=json.loads((args.output/'export.json').read_text())
        self.assertEqual(cached['maps'],new['maps'])
        self.assertEqual(cached['last_projection_execution'],new['last_projection_execution'])


if __name__=='__main__':unittest.main()
