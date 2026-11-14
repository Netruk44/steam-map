"""CPU UMAP perspectives sharing one invocation-local nearest-neighbor bank."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import multiprocessing
import os
from pathlib import Path
import resource
import tempfile
import time
import warnings
import numpy as np


def execution_options(args, maps):
    budget=max(1,min(24,os.cpu_count() or 1))
    requested=getattr(args,'map_workers',3)
    if requested<1:raise ValueError('Map workers must be positive')
    workers=min(max(1,maps),requested)
    threads=getattr(args,'threads_per_map',None)
    neighbor_threads=getattr(args,'neighbor_threads',None)
    threads=max(1,(os.cpu_count() or 1)//workers) if threads is None else threads
    neighbor_threads=budget if neighbor_threads is None else neighbor_threads
    if workers<1 or threads<1 or neighbor_threads<1:
        raise ValueError('Map workers and thread counts must be positive')
    if max(threads,neighbor_threads)>(os.cpu_count() or 1):
        raise ValueError('Thread count exceeds available logical CPU cores')
    return {'workers':workers,'threads_per_map':threads,'neighbor_threads':neighbor_threads}


@contextmanager
def cpu_threads(count):
    import numba
    from threadpoolctl import threadpool_limits
    original=numba.get_num_threads()
    try:
        numba.set_num_threads(count)
        # Numba owns the CPU budget; avoid nested BLAS pools per process.
        with threadpool_limits(limits=1):yield
    finally:numba.set_num_threads(original)


def build_neighbors(values, neighbors, threads, seed=42):
    from sklearn.utils import check_random_state
    from umap import umap_
    with cpu_threads(threads):
        indices,distances,_=umap_.nearest_neighbors(values,neighbors,'cosine',{},True,
            check_random_state(seed),n_jobs=threads,compatibility_layout=False,
            nearest_neighbor_backend='pynndescent',graph_only=True,verbose=True)
    if indices.shape!=distances.shape or indices.shape!=(len(values),neighbors):
        raise ValueError('Nearest-neighbor bank changed membership or neighbor count')
    if (not np.issubdtype(indices.dtype,np.integer) or np.any(indices < -1)
            or np.any(indices>=len(values)) or np.isnan(distances).any() or np.any(distances < -1e-5)):
        raise ValueError(f'Invalid nearest-neighbor bank (minimum distance {np.nanmin(distances):g})')
    # Cosine implementations can produce tiny negatives for identical/nearly
    # identical vectors. Preserve the mathematical zero-distance boundary.
    negative=int(np.count_nonzero(distances<0))
    if negative:
        print(f'Clamp {negative} cosine distances in [{float(distances.min()):g}, 0) to zero (roundoff)',flush=True)
        np.maximum(distances,0,out=distances)
    distances[indices<0]=np.inf
    return indices,distances


def fit_map(job):
    """Spawn-safe numeric worker; never opens the source DB or writes a manifest."""
    import umap
    values=np.load(job['profiles'],mmap_mode='r')
    # UMAP mutates supplied KNN arrays. Copy-on-write mappings isolate workers
    # and seeds while leaving the common temporary files unchanged.
    indices=np.load(job['indices'],mmap_mode='c')
    distances=np.load(job['distances'],mmap_mode='c')
    phases={}
    class TimedUMAP(umap.UMAP):
        def _fit_embed_data(self,*args,**kwargs):
            started=time.perf_counter()
            try:return super()._fit_embed_data(*args,**kwargs)
            finally:phases['initialization_layout_seconds']=time.perf_counter()-started
    before=resource.getrusage(resource.RUSAGE_SELF);started=time.perf_counter()
    with cpu_threads(job['threads']),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message=r'precomputed_knn\[2\].*')
        mapper=TimedUMAP(n_neighbors=job['neighbors'],min_dist=job['min_dist'],n_components=2,
            metric='cosine',random_state=job['seed'],init=job['init'],n_epochs=job['epochs'],
            repulsion_strength=job['repulsion'],
            compatibility_layout=False,optimizer='adam',n_jobs=job['threads'],
            precomputed_knn=(indices,distances,None),force_approximation_algorithm=True,
            verbose=True,tqdm_kwds={'smoothing':0,'desc':f"UMAP seed {job['seed']}"})
        xy=mapper.fit_transform(values)
    elapsed=time.perf_counter()-started;after=resource.getrusage(resource.RUSAGE_SELF)
    cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
    if xy.shape!=(len(values),2) or not np.isfinite(xy).all():
        raise ValueError('Invalid UMAP output')
    stats={'seed':job['seed'],'pid':os.getpid(),'threads':job['threads'],'fit_seconds':elapsed,
        'cpu_seconds':cpu,'average_cpu_cores':cpu/elapsed if elapsed else 0,
        'effective_n_jobs':getattr(mapper,'n_jobs',job['threads']),
        'repulsion_strength':job['repulsion'],
        'peak_process_rss_bytes':after.ru_maxrss if os.uname().sysname=='Darwin' else after.ru_maxrss*1024,
        **phases,'fit_setup_graph_seconds':elapsed-phases.get('initialization_layout_seconds',elapsed)}
    return job['seed'],np.asarray(xy,dtype=np.float32),stats


def _terminate(pool):
    # Python 3.12 has no public terminate_workers(). Do not wait for lengthy
    # sibling layouts after an exception or Ctrl-C; completed maps are durable.
    processes=list((getattr(pool,'_processes',None) or {}).values())
    for process in processes:
        if process.is_alive():process.terminate()
    pool.shutdown(wait=True,cancel_futures=True)


def perspectives(profiles, seeds, *, neighbors, min_dist, epochs, init, options,
                 repulsion=4.,temporary_parent=None, report=None, worker=None):
    """Yield completed maps; graph files exist only for this invocation."""
    if not seeds:return
    worker=worker or fit_map
    values=np.load(profiles,mmap_mode='r')
    if len(values)<=2:
        for seed in seeds:
            xy=np.zeros((len(values),2),dtype=np.float32);xy[:,0]=np.arange(len(values))
            yield seed,xy,{'seed':seed,'fit_seconds':0.}
        return
    with tempfile.TemporaryDirectory(prefix='.umap-invocation-',dir=temporary_parent) as scratch:
        started=time.perf_counter()
        if report:report({'phase':'nearest neighbors','neighbor_threads':options['neighbor_threads']})
        indices,distances=build_neighbors(values,neighbors,options['neighbor_threads'])
        graph_seconds=time.perf_counter()-started
        ip=Path(scratch)/'indices.npy';dp=Path(scratch)/'distances.npy'
        np.save(ip,indices);np.save(dp,distances)
        sha=hashlib.sha256()
        for a in [indices,distances]:sha.update(memoryview(np.ascontiguousarray(a)).cast('B'))
        if report:report({'phase':'layouts','nearest_neighbor_seconds':graph_seconds,
            'neighbor_bank_sha256':sha.hexdigest(),'neighbor_seed':42,**options})
        del indices,distances,values
        jobs=[{'profiles':str(Path(profiles).resolve()),'indices':str(ip),'distances':str(dp),
            'neighbors':neighbors,'min_dist':min_dist,'epochs':epochs,'init':init,
            'repulsion':repulsion,
            'seed':seed,'threads':options['threads_per_map']} for seed in seeds]
        if options['workers']==1:
            for job in jobs:yield worker(job)
        else:
            pool=ProcessPoolExecutor(max_workers=options['workers'],mp_context=multiprocessing.get_context('spawn'))
            try:
                pending={pool.submit(worker,job):job['seed'] for job in jobs}
                for future in as_completed(pending):
                    result=future.result()
                    if result[0]!=pending[future]:raise ValueError('Projection worker changed seed identity')
                    yield result
            except BaseException:
                _terminate(pool);raise
            else:pool.shutdown(wait=True)
