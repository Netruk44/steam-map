# Direct processing storage contract

Implementation baseline: `baseline.json` was collected from explicit read-only
catalogue and legacy DB connections. `datasets/__source` was not opened. The
current catalogue is authoritative; the old mid-refresh raw DB is disposable.

The executable version-1 DDL is in `shared/storage/schema.py`. The physical
namespace is `rp_`; initialization preserves existing raw/legacy tables. Each
file has a UUID in `rp_dataset` and a storage schema version separate from the
legacy pipeline recipe/schema metadata in `rp_meta`.

## Raw data and source history

`appreviews` is the current raw corpus. Fresh/migrated processing files use the
composite key `(appid, recommendationid)`: the actual catalogue contains 1,869
shared recommendation IDs, each occurring under two apps. These are distinct
existing cases and must not be silently dropped or remapped. The archive and
existing legacy fixture keep their original raw schema. A global-key legacy
destination rejects a refresh requiring shared occurrences instead of replacing
another app's raw row. See `source-identities.json` for the complete count and
examples. `rp_review_keys` stores stable case IDs,
recommendation IDs and current version fingerprints; `rp_review_versions` stores
exact version evidence. `rp_reviews` joins stable keys to canonical raw text and
rejects every queued occurrence. Triggers queue a changed key atomically with the
raw edit; reconciliation verifies its text/hash and clears the queue in the same
commit. A model call therefore cannot see a changed raw review with an old
fingerprint. Normal queries do not reread historical text just to establish freshness. The stable key's integer rowid supplies token-density keyset
pagination; it is independent of raw `REPLACE` rowids. `rp_games` reads canonical
app metadata, review summaries and tags. There is no refreshed active text clone.

Raw-table triggers queue source changes and invalidate pages/profiles atomically
with the raw write. Prior raw rows are observed before `INSERT` to preserve
`REPLACE` evidence even with recursive triggers disabled. Ignored inserts can
record an observed prior raw row, but do not archive processing selections or
invalidate pages. An unchanged text replacement retains current processing work.
Rolled-back raw writes also roll back history/queue/invalidation. Classification,
hashing, inference and recounts do not run inside these triggers.

Reconciliation registers hashes in bounded transactions and archives old
attempts/selections before clearing their current versions. It preserves
quarantines, policy overrides, transforms and vector caches. Missing incoming
IDs are retained by refresh; recorded app/review limits are respected. Explicit
raw blanking/deletion deactivates current
processing inputs. A full scan is available for initial registration/recovery.
Direct/unattributed raw edits use a null review import origin and history import
ID 0 with an explicit change context. They are not falsely attributed to the
last upstream import. The legacy `source_revision` remains the explicit import
counter; exact per-review hashes and page/profile signatures govern freshness.

## Transitional stage access

Stage SQL is routed through a small identifier adapter that preserves the
validated stage algorithms after extraction. Only known table names in table/qualifier positions are
mapped to the `rp_` namespace. SQL string literals, parameter values and column
names such as `packed_games.pages` are not data migrations. The obsolete
`reviews_source_versions` index hint is removed for the view. Native SQLite
row counts and transaction semantics are retained. Raw source writers use
physical raw tables directly and do not need the adapter or Python UDFs.

Historical catalogue replay is retained under `tools/legacy_catalogue` and in an
explicit compatibility workspace. The supported production command is
`tools/process_dataset.py STAGE --db FILE`; it binds only the selected DB for
that invocation. A work directory holds rebuildable assets/progress/reports,
never authoritative DB location. Spawned embedding workers only read resolved
resources; packing workers reopen the selected physical DB with the adapter.

## Provenance, resources and ownership

Model/prompt/packing and input-policy identities remain unchanged. Small chosen
configuration bytes are stored in `rp_resources`; code/tokenizer resources have
hashes and retrievable Git revision/path records. Their materialized cache can
be rebuilt without the catalogue directory. Unique external code must be
published/versioned before registration accepts it. No weights or full vendor
source payloads are bulk-imported into SQLite. Quarantine/activation evidence
is retained in `rp_evidence`; HTML and exploratory measurement caches remain
reconstructible artifacts.

Stage locks use selected local file identity, so changing the work directory or
using a file alias does not create another writer slot. Export ownership uses
dataset UUID; the recorded old catalogue path permits verified owner-marker
adoption without changing compatible coordinates. An independent fork will need
a new UUID and explicit lineage; copying files does not merge divergent work.

## Refresh and migration

`refresh-source --db DEST --source-db UPSTREAM` reads upstream with SQLite
`mode=ro`/query-only, and changes only destination raw tables. Omitting the source
uses destination `upstream_source`, never the writable-target argument. New
defaults are adopted after successful refresh, while interrupted attempts retain
their own lineage. Ordinary stages do not follow upstream paths.

Path guards run before writes/lock/output creation and reject `__source` roots,
file aliases and source-as-destination for processing and maintenance. Only
deliberate Steam ingestion can write the raw archive. Stage 02 can explicitly
target `datasets/__source/source.db` to write Steam tags and fetch bookkeeping.
Refresh imports tag names and replaces memberships only for apps with upstream
tags or a recorded successful tag fetch (which can return an empty list).
Generic raw merge source attachments are read-only;
`IGNORE` and explicit `REPLACE` retain their distinct semantics.

Some SQLite builds cannot read a WAL database in `mode=ro` when the WAL or
shared-memory sidecar is absent. For a validated processing destination, the
schema probe can retry with `mode=rw` (no file creation) and
`PRAGMA query_only=ON`, allowing SQLite to manage its sidecars while blocking SQL
writes on the reader. Upstream connections still use `mode=ro`.

Catalogue migration uses an immutable recovery snapshot, chunk ledgers and
exact vector bytes/checksums. It constructs canonical raw tables from catalogue
text/metadata and records unavailable full Steam payloads explicitly. Migrated
tag names use negative synthetic IDs to avoid collisions with real Steam tag
IDs during later partial refreshes. All extant cached vectors, including
unreferenced entries, survive migration; pruning resumes only after acceptance.

The 2025 `qwen3-4b` fixture is writable by user authorization, and validates
additive namespace/legacy-vector compatibility. Its legacy completion/provenance
does not imply modern stage completion. The current catalogue requires its own
full migration/evidence parity rehearsal. No live upstream refresh is run as
part of validation.
