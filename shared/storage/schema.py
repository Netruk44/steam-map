"""Version 1 direct-file schema. Raw Steam tables are the active corpus."""

RAW_SCHEMA = '''
CREATE TABLE IF NOT EXISTS gamelist(datajson TEXT,appid INTEGER PRIMARY KEY,name TEXT);
CREATE TABLE IF NOT EXISTS appdetails(datajson TEXT,appid INTEGER PRIMARY KEY,storedescription TEXT,type TEXT,content_descriptors TEXT);
CREATE TABLE IF NOT EXISTS appreviews(datajson TEXT,recommendationid INTEGER NOT NULL,appid INTEGER NOT NULL,review TEXT,PRIMARY KEY(appid,recommendationid));
CREATE INDEX IF NOT EXISTS appreviews_appid_index ON appreviews(appid);
CREATE INDEX IF NOT EXISTS rp_raw_recommendation ON appreviews(recommendationid);
CREATE TABLE IF NOT EXISTS appdetails_reviewsummary(appid INTEGER PRIMARY KEY,review_score INTEGER,review_score_desc TEXT,total_positive INTEGER,total_negative INTEGER,total_reviews INTEGER);
CREATE TABLE IF NOT EXISTS tags(datajson TEXT,tagid INTEGER PRIMARY KEY,name TEXT);
CREATE TABLE IF NOT EXISTS app_tags(appid INTEGER,tagid INTEGER,PRIMARY KEY(appid,tagid));
CREATE INDEX IF NOT EXISTS app_tags_appid_index ON app_tags(appid);
'''

# Raw triggers queue changed occurrences in the same transaction as the edit.
# The active view rejects queued keys until reconciliation verifies the exact
# raw text/hash and clears the queue atomically. Historical text remains in
# rp_review_versions as evidence; normal reads need no second text-table join.
SCHEMA = '''
CREATE TABLE rp_dataset(singleton INTEGER PRIMARY KEY CHECK(singleton=1),identity TEXT NOT NULL UNIQUE,storage_version INTEGER NOT NULL);
CREATE TABLE rp_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE rp_resources(name TEXT PRIMARY KEY,sha TEXT NOT NULL,content BLOB,origin TEXT NOT NULL);
CREATE TABLE rp_migration(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE rp_review_keys(id TEXT PRIMARY KEY,appid INTEGER NOT NULL,recommendationid INTEGER NOT NULL,sha TEXT NOT NULL,source_import INTEGER,active INTEGER NOT NULL DEFAULT 1);
CREATE INDEX rp_keys_app ON rp_review_keys(appid,recommendationid);
CREATE INDEX rp_keys_recommendation ON rp_review_keys(recommendationid,active);
CREATE TABLE rp_review_versions(review_id TEXT NOT NULL,sha TEXT NOT NULL,text TEXT NOT NULL,PRIMARY KEY(review_id,sha)) WITHOUT ROWID;
CREATE TABLE rp_dirty_reviews(appid INTEGER NOT NULL,recommendationid INTEGER NOT NULL,PRIMARY KEY(appid,recommendationid)) WITHOUT ROWID;
CREATE TABLE rp_raw_history(id INTEGER PRIMARY KEY,recommendationid INTEGER,appid INTEGER,review TEXT,datajson TEXT);
CREATE TABLE rp_attempts(review_id TEXT NOT NULL REFERENCES rp_review_keys(id),pass TEXT NOT NULL,name TEXT NOT NULL,data TEXT NOT NULL,PRIMARY KEY(review_id,pass,name));
CREATE TABLE rp_segments(review_id TEXT PRIMARY KEY REFERENCES rp_review_keys(id),offsets TEXT NOT NULL,outcome TEXT NOT NULL,selected TEXT,data TEXT NOT NULL);
CREATE INDEX rp_segment_outcome ON rp_segments(outcome);
CREATE TABLE rp_resolved(review_id TEXT PRIMARY KEY REFERENCES rp_review_keys(id));
CREATE TABLE rp_packed_games(appid INTEGER PRIMARY KEY REFERENCES gamelist(appid),snippets INTEGER,pages INTEGER);
CREATE TABLE rp_pages(id TEXT PRIMARY KEY,appid INTEGER NOT NULL REFERENCES gamelist(appid),number INTEGER,body TEXT NOT NULL,tokens INTEGER NOT NULL,input_tokens INTEGER NOT NULL,oversize INTEGER NOT NULL,members TEXT NOT NULL,document_sha TEXT NOT NULL);
CREATE INDEX rp_pages_app ON rp_pages(appid,number);
CREATE INDEX rp_pages_doc ON rp_pages(document_sha);
CREATE TABLE rp_vectors(document_sha TEXT PRIMARY KEY,dimension INTEGER NOT NULL,vector BLOB NOT NULL,sha TEXT NOT NULL);
CREATE TABLE rp_profiles(appid INTEGER PRIMARY KEY REFERENCES gamelist(appid),dimension INTEGER NOT NULL,vector BLOB NOT NULL,sha TEXT NOT NULL);
CREATE TABLE rp_profile_inputs(appid INTEGER PRIMARY KEY REFERENCES rp_profiles(appid) ON DELETE CASCADE,signature TEXT NOT NULL,embedded_pages INTEGER NOT NULL,total_pages INTEGER NOT NULL,source_tokens INTEGER NOT NULL);
CREATE TABLE rp_source_imports(id INTEGER PRIMARY KEY,source_path TEXT NOT NULL,started REAL NOT NULL,status TEXT NOT NULL,summary TEXT NOT NULL);
CREATE TABLE rp_review_history(version INTEGER PRIMARY KEY,import_id INTEGER NOT NULL,review_id TEXT NOT NULL,old_sha TEXT NOT NULL,data TEXT NOT NULL);
CREATE INDEX rp_history_review ON rp_review_history(review_id,version);
CREATE TABLE rp_input_policies(id INTEGER PRIMARY KEY,sha TEXT UNIQUE NOT NULL,config TEXT NOT NULL);
CREATE TABLE rp_review_input_checks(review_id TEXT PRIMARY KEY REFERENCES rp_review_keys(id) ON DELETE CASCADE,source_sha TEXT NOT NULL,policy_id INTEGER NOT NULL REFERENCES rp_input_policies(id)) WITHOUT ROWID;
CREATE TABLE rp_review_input_transforms(review_id TEXT NOT NULL,source_sha TEXT NOT NULL,policy_sha TEXT NOT NULL,text TEXT NOT NULL,sha TEXT NOT NULL,data TEXT NOT NULL,PRIMARY KEY(review_id,source_sha,policy_sha)) WITHOUT ROWID;
CREATE TABLE rp_review_input_allow(review_id TEXT NOT NULL,source_sha TEXT NOT NULL,policy_sha TEXT NOT NULL,reason TEXT NOT NULL,PRIMARY KEY(review_id,source_sha,policy_sha)) WITHOUT ROWID;
CREATE TABLE rp_review_compression_checks(review_id TEXT PRIMARY KEY REFERENCES rp_review_keys(id) ON DELETE CASCADE,source_sha TEXT NOT NULL,policy_sha TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE rp_review_token_density_checks(review_id TEXT PRIMARY KEY REFERENCES rp_review_keys(id) ON DELETE CASCADE,source_sha TEXT NOT NULL,input_sha TEXT NOT NULL,policy_sha TEXT NOT NULL,utf8_bytes INTEGER NOT NULL,content_tokens INTEGER) WITHOUT ROWID;
CREATE TABLE rp_quarantine_batches(id TEXT PRIMARY KEY,created REAL NOT NULL,manifest TEXT NOT NULL);
CREATE TABLE rp_review_quarantine(review_id TEXT NOT NULL,text_sha256 TEXT NOT NULL,reason TEXT NOT NULL,batch TEXT NOT NULL REFERENCES rp_quarantine_batches(id),PRIMARY KEY(review_id,text_sha256));
CREATE TABLE rp_evidence(name TEXT PRIMARY KEY,sha TEXT NOT NULL,content BLOB NOT NULL);
CREATE VIEW rp_reviews AS SELECT k.id,k.appid,k.recommendationid,r.review AS text,k.sha,k.source_import,k.rowid AS rowid
 FROM rp_review_keys k JOIN appreviews r ON r.recommendationid=k.recommendationid AND r.appid=k.appid
 WHERE k.active=1 AND NOT EXISTS(SELECT 1 FROM rp_dirty_reviews q
  WHERE q.appid=k.appid AND q.recommendationid=k.recommendationid);
CREATE VIEW rp_games AS SELECT g.appid,g.name AS label,s.total_reviews,s.review_score,
 json_set(CASE WHEN json_valid(d.datajson) AND json_type(d.datajson)='object' THEN d.datajson ELSE '{}' END,
 '$._review_description',CASE WHEN s.appid IS NULL THEN 'unknown' ELSE s.review_score_desc END,
 '$._tags',json(COALESCE((SELECT json_group_array(name) FROM
  (SELECT t.name FROM tags t JOIN app_tags a ON a.tagid=t.tagid WHERE a.appid=g.appid ORDER BY t.name)),'[]'))) AS details
 FROM gamelist g LEFT JOIN appdetails d USING(appid) LEFT JOIN appdetails_reviewsummary s USING(appid);
CREATE VIEW rp_primary_reviews AS SELECT r.* FROM rp_reviews r WHERE NOT EXISTS
 (SELECT 1 FROM rp_review_quarantine q WHERE q.review_id=r.id AND q.text_sha256=r.sha);
CREATE VIEW rp_primary_segments AS SELECT s.* FROM rp_segments s JOIN rp_primary_reviews r ON r.id=s.review_id;
'''


def triggers():
    """External writers need no Python UDF or connection-specific PRAGMA.

    BEFORE INSERT observes a prior row even for REPLACE with recursive_triggers
    off. An ignored insert may also preserve an observed row, but cannot archive
    processing selections or invalidate a game: only committed AFTER events do.
    """
    sql = '''
CREATE TRIGGER rp_before_review_insert BEFORE INSERT ON appreviews
 WHEN EXISTS(SELECT 1 FROM appreviews WHERE recommendationid=NEW.recommendationid AND
 (appid IS NOT NEW.appid OR review IS NOT NEW.review OR datajson IS NOT NEW.datajson))
 BEGIN INSERT INTO rp_raw_history(recommendationid,appid,review,datajson)
 SELECT recommendationid,appid,review,datajson FROM appreviews WHERE recommendationid=NEW.recommendationid; END;
'''
    for event in ['INSERT', 'UPDATE', 'DELETE']:
        refs = ['NEW'] if event == 'INSERT' else ['OLD'] if event == 'DELETE' else ['OLD', 'NEW']
        when = ' WHEN OLD.appid IS NOT NEW.appid OR OLD.recommendationid IS NOT NEW.recommendationid OR OLD.review IS NOT NEW.review' if event=='UPDATE' else ''
        if event=='INSERT':
            when = ''' WHEN NOT EXISTS(SELECT 1 FROM rp_review_keys k JOIN rp_review_versions v
             ON v.review_id=k.id AND v.sha=k.sha WHERE k.recommendationid=NEW.recommendationid
             AND k.appid=NEW.appid AND k.active=1 AND v.text=NEW.review)'''
        sql += f'CREATE TRIGGER rp_after_review_{event.lower()} AFTER {event} ON appreviews{when} BEGIN\n'
        if event in ['UPDATE', 'DELETE']:
            sql += 'INSERT INTO rp_raw_history(recommendationid,appid,review,datajson) VALUES(OLD.recommendationid,OLD.appid,OLD.review,OLD.datajson);\n'
        for ref in refs:
            # An outer UPSERT can override a trigger's OR IGNORE conflict
            # policy. Avoid the conflict entirely for UPDATE's OLD/NEW pair.
            sql += f'INSERT INTO rp_dirty_reviews SELECT {ref}.appid,{ref}.recommendationid WHERE NOT EXISTS(SELECT 1 FROM rp_dirty_reviews WHERE appid={ref}.appid AND recommendationid={ref}.recommendationid);\n'
            for table in ['profile_inputs', 'profiles', 'pages', 'packed_games']:
                sql += f'DELETE FROM rp_{table} WHERE appid={ref}.appid;\n'
        if event=='INSERT':
            # A legacy raw table may still have a globally unique review ID.
            # REPLACE can remove a different app's occurrence without firing
            # DELETE triggers; queue/invalidate only keys that actually vanished.
            missing='SELECT k.appid FROM rp_review_keys k WHERE k.recommendationid=NEW.recommendationid AND NOT EXISTS(SELECT 1 FROM appreviews r WHERE r.appid=k.appid AND r.recommendationid=k.recommendationid)'
            sql += 'INSERT INTO rp_dirty_reviews SELECT k.appid,k.recommendationid FROM rp_review_keys k WHERE k.recommendationid=NEW.recommendationid AND NOT EXISTS(SELECT 1 FROM appreviews r WHERE r.appid=k.appid AND r.recommendationid=k.recommendationid) AND NOT EXISTS(SELECT 1 FROM rp_dirty_reviews q WHERE q.appid=k.appid AND q.recommendationid=k.recommendationid);\n'
            for table in ['profile_inputs','profiles','pages','packed_games']:
                sql += f'DELETE FROM rp_{table} WHERE appid IN ({missing});\n'
        sql += 'END;\n'
    return sql
