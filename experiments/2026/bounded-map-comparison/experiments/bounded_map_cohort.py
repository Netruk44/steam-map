"""Predeclared related-game candidates, fixed before new embeddings or maps."""
# Families are selection aids for visual discussion, not exhaustive relevance labels.
FAMILIES = {
 'source_shooters': {'anchors':[240], 'games':[240,10,730,300,320,440]},
 'factory_logistics': {'anchors':[427520,526870,1366540], 'games':[427520,526870,1366540,1594320,1457320,983870,1318690,2162800,1112790,1894430]},
 'farming_life': {'anchors':[413150,1472660], 'games':[413150,1472660,599140,1432860,666140,1084600,1158160,1245560]},
 'cleanup_exploration': {'anchors':[1472660,1644940], 'games':[1472660,1644940,1856030,1290000,1210250]},
 'open_world_action': {'anchors':[3240220], 'games':[3240220,271590,447040,307690,55230,225540]},
 'vr_jobs': {'anchors':[832720], 'games':[832720,704300,1571380,448280,726830,1358140]},
 'arcade_table_sports': {'anchors':[259510], 'games':[259510,750330,1233690,428080]},
 'comic_adventure': {'anchors':[899610,2727660], 'games':[899610,2727660,503400,1071130,1240210,1985690,409160,221910,1703340,927270]},
 'contrasts': {'anchors':[], 'games':[255710,949230,916440,375910,268500,244210,646570,620,620980]},
}
ANCHORS=sorted({a for f in FAMILIES.values() for a in f['anchors']})
APPIDS=sorted({a for f in FAMILIES.values() for a in f['games']})
UMAP_SETTINGS={'n_neighbors':10,'min_dist':0.01,'n_components':2,'metric':'precomputed','init':'spectral',
               'n_epochs':500,'spread':1.0,'negative_sample_rate':5,'repulsion_strength':1.0,'learning_rate':1.0,'n_jobs':1}
UMAP_SEEDS=[0,1,2,3,4]
MAP_BOOTSTRAPS=[0,1,2]
REPEATS=12
SAMPLING_SEED=45
