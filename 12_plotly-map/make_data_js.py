import hnswlib
import numpy as np
import sqlite3
import pickle
#import tqdm
from tqdm.notebook import tqdm, trange
import time
import json
import multiprocessing

run_plot = True
run_html_generation = True

#plot_type = 'description'
#plot_type = 'reviews'
plot_type = 'mixed'

conn = sqlite3.connect('../steam_qwen3.db')

# Helper functions

def get_any_description_embedding():
    c = conn.cursor()

    c.execute(f'''
        SELECT embedding FROM description_embeddings LIMIT 1
    ''')
    results = c.fetchone()[0]

    c.close()

    return pickle.loads(results)

def get_description_embeddings_for_appid(appid):
    c = conn.cursor()
    #
    c.execute(f'''
        SELECT embedding FROM description_embeddings WHERE appid = ?
    ''', (appid,))
    #results = c.fetchone()[0]
    results = c.fetchall()
    #
    c.close()
    #
    if len(results) == 0:
        return []
    #    raise ValueError(f'No description embedding found for appid {appid}')
    #print(type(results))
    #
    #return pickle.loads(results[0][0])
    #
    embedding, = results[0]
    return pickle.loads(embedding)
    #
    #return [pickle.loads(embedding) for embedding, in results]

def get_review_embeddings_for_appid(appid):
    c = conn.cursor()
    #
    c.execute(f'''
        SELECT recommendationid, embedding
        FROM review_embeddings
        WHERE appid = ?
    ''', (appid,))
    results = c.fetchall()
    #
    c.close()
    #
    #if len(results) == 0:
    #    raise ValueError(f'No review embeddings found for appid {appid}')
    #
    return {recommendationid: pickle.loads(embedding) for recommendationid, embedding in results}

def get_count_appids_with_description_embeddings():
    c = conn.cursor()

    c.execute(f'''
        SELECT COUNT(DISTINCT appid) FROM description_embeddings
    ''')
    results = c.fetchone()[0]

    c.close()

    return results

def get_count_appids_with_description_and_review_embeddings():
    c = conn.cursor()

    c.execute(f'''
        SELECT COUNT(DISTINCT appid) FROM description_embeddings
        WHERE appid IN (
            SELECT DISTINCT appid FROM review_embeddings
        )
    ''')
    results = c.fetchone()[0]

    c.close()

    return results

def get_count_appids_with_description_or_review_embeddings():
    c = conn.cursor()

    c.execute(f'''
        SELECT COUNT(DISTINCT appid) FROM (
            SELECT appid FROM description_embeddings
            UNION
            SELECT appid FROM review_embeddings
        )
    ''')
    results = c.fetchone()[0]

    c.close()

    return results

def get_count_appids_with_review_embeddings():
    c = conn.cursor()

    c.execute(f'''
        SELECT COUNT(DISTINCT appid) FROM review_embeddings
    ''')
    results = c.fetchone()[0]

    c.close()

    return results

def get_all_description_embeddings_generator(page_size):
    c = conn.cursor()

    c.execute(f'''
        SELECT appid, embedding FROM description_embeddings
    ''')

    while True:
        results = c.fetchmany(page_size)
        if not results:
            break
        for appid, embedding in results:
            yield appid, pickle.loads(embedding)

    c.close()

def get_batched_description_embeddings_generator(page_size):
    c = conn.cursor()

    c.execute(f'''
        SELECT appid, embedding FROM description_embeddings
    ''')

    while True:
        results = c.fetchmany(page_size)
        if not results:
            break
        yield [(appid, pickle.loads(embedding)) for appid, embedding in results]

    c.close()

def get_all_review_embeddings_generator(page_size):
    c = conn.cursor()

    c.execute(f'''
        SELECT appid, embedding FROM review_embeddings
    ''')

    while True:
        results = c.fetchmany(page_size)
        if not results:
            break
        for appid, embedding in results:
            yield appid, pickle.loads(embedding)

    c.close()

def get_appids_with_reviews():
    c = conn.cursor()

    c.execute(f'''
        SELECT DISTINCT appid FROM review_embeddings
    ''')

    results = c.fetchall()

    c.close()

    return [appid for appid, in results]

def get_appids_with_descriptions():
    c = conn.cursor()

    c.execute(f'''
        SELECT DISTINCT appid FROM description_embeddings
    ''')
    results = c.fetchall()

    c.close()

    return [appid for appid, in results]

def get_json_for_appid(appid):

    c = conn.cursor()

    c.execute(f'''
        SELECT datajson FROM appdetails WHERE appid = ?
    ''', (appid,))
    results = c.fetchall()

    c.close()

    return json.loads(results[0][0])

def get_review_summary_for_appid(appid):
    c = conn.cursor()

    c.execute(f'''
        SELECT review_score, review_score_desc, total_positive, total_negative, total_reviews
        FROM appdetails_reviewsummary 
        WHERE appid = ?
    ''', (appid,))
    results = c.fetchall()

    c.close()

    if len(results) == 0:
       return {}

    (review_score, review_description, total_positive, total_negative, total_reviews) = results[0]

    return {
       'appid': appid,
       'review_score': review_score,
       'review_description': review_description,
       'total_positive': total_positive,
       'total_negative': total_negative,
       'total_reviews': total_reviews
    }

def mean_pooling(embeddings):
    mean = np.sum(embeddings, axis=0) / len(embeddings)
    return mean / np.linalg.norm(mean)

def pool_description_embeddings(embeddings):
  # embeddings[chunk_size][embedding_dim]
  return mean_pooling(embeddings)

def pool_review_embeddings(embeddings):
  # embeddings[review_id][chunk_size][embedding_dim]
  flat_embeddings = [review_embedding for review_id in embeddings for review_embedding in embeddings[review_id]]
  # flat_embeddings[chunk_size][embedding_dim]
  return mean_pooling(flat_embeddings)

def get_pooled_description_embedding_for_appid(appid):
    return mean_pooling(get_description_embeddings_for_appid(appid))

def get_pooled_review_embeddings_for_appid(appid):
    all_review_embeddings = get_review_embeddings_for_appid(appid)
    flat_review_embeddings = [review_embedding for review_id in all_review_embeddings for review_embedding in all_review_embeddings[review_id]]
    return mean_pooling(flat_review_embeddings)

def get_medoid_review_embeddings_for_appid(appid):
    # medoid: "most central review" - The review in the middle of all review embeddings, an 'average' review of the game.
    all_review_embeddings = get_review_embeddings_for_appid(appid)
    flat_review_embeddings = np.array([review_embedding for review_id in all_review_embeddings for review_embedding in all_review_embeddings[review_id]])
    centroid = flat_review_embeddings.mean(axis=0)
    idx = np.argmin(np.linalg.norm(flat_review_embeddings - centroid, axis=1))
    
    return flat_review_embeddings[idx]

def get_reviews_by_appid_batched(page_size=1000):
    appids = get_appids_with_reviews()

    for i in range(0, len(appids), page_size):
        yield [(appid, get_pooled_review_embeddings_for_appid(appid)) for appid in appids[i:i+page_size]]

def get_mixed_by_appid_batched(page_size = 1000, review_weight = 0.5):
  appids_with_description_embeddings = set(get_appids_with_descriptions())
  appids_with_reviews = set(get_appids_with_reviews())
  appids = list(appids_with_description_embeddings.union(appids_with_reviews))
  #appids = list(appids_with_description_embeddings.intersection(appids_with_reviews))


  for i in trange(0, len(appids), page_size, desc="Loading embeddings..."):
    page = []
    for appid in appids[i:i+page_size]:
      all_description_embeddings = get_description_embeddings_for_appid(appid)
      all_review_embeddings = get_review_embeddings_for_appid(appid)

      if len(all_review_embeddings) == 0 and len(all_description_embeddings) == 0:
        raise ValueError(f"No description or review embeddings found for appid {appid}")
      
      if len(all_review_embeddings) == 0:
        #review_weight = 0.0
        description_embedding = pool_description_embeddings(all_description_embeddings)
        page.append((appid, description_embedding))
      elif len(all_description_embeddings) == 0:
        #review_weight = 1.0
        review_embedding = pool_review_embeddings(all_review_embeddings)
        page.append((appid, review_embedding))
      else:
        # Weighted average of description and review embeddings
        description_embedding = pool_description_embeddings(all_description_embeddings)
        review_embedding = pool_review_embeddings(all_review_embeddings)
        final_embedding = review_weight * review_embedding + (1.0 - review_weight) * description_embedding

        '''
        if description_embedding.shape != review_embedding.shape:
          print(f"All description embeddings length: {len(all_description_embeddings)}")
          for desc in all_description_embeddings:
            #print(f"Description embedding shape: {desc.shape}")
            print(f"Element[] length: {len(desc)}")
            print(f"Element[][] length: {len(desc[0])}")
          print(f"Description embedding shape: {description_embedding.shape}, Review embedding shape: {review_embedding.shape}")
          print("")
        '''

        #yield [(appid, final_embedding)]
        page.append((appid, final_embedding))
    yield page


def get_exclusive_mixed_by_appid_batched(page_size = 1000, review_weight = 0.5):
  appids_with_description_embeddings = set(get_appids_with_descriptions())
  appids_with_reviews = set(get_appids_with_reviews())
  appids = list(appids_with_description_embeddings.intersection(appids_with_reviews))

  for i in trange(0, len(appids), page_size, desc="Loading embeddings..."):
    page = []
    for appid in appids[i:i+page_size]:
      #all_description_embeddings = get_description_embeddings_for_appid(appid)
      description_embedding = get_pooled_description_embedding_for_appid(appid)
      #description_embedding = np.array(all_description_embeddings[0])
      
      #all_review_embeddings = get_review_embeddings_for_appid(appid)
      review_embedding = get_pooled_review_embeddings_for_appid(appid)
      #review_embedding = get_medoid_review_embeddings_for_appid(appid)

      # Weighted average of description and review embeddings
      #description_embedding = pool_description_embeddings(all_description_embeddings)
      #review_embedding = pool_review_embeddings(all_review_embeddings)
      final_embedding = review_weight * review_embedding + (1.0 - review_weight) * description_embedding
      
      # Normalization
      final_embedding = final_embedding / np.linalg.norm(final_embedding)
      page.append((appid, final_embedding))
    yield page

def get_index_dimension():
    return len(get_any_description_embedding()[0])


import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap


# Step 1: Load your embeddings dataset
# Assuming embeddings is a numpy array of shape (n_samples, 768)
# Replace this with your actual data loading code
#embeddings = np.load('path_to_your_embeddings.npy')


embeddings = []
appids = []
review_weight = 0.7
html_data = []

# Description embeddings
if plot_type == 'description':
  for appid in tqdm(get_appids_with_descriptions(), desc='Loading embeddings'):
    appids.append(appid)
    embeddings.append(get_pooled_description_embedding_for_appid(appid))
    if run_html_generation:
      html_data.append(get_json_for_appid(appid))

# Review embeddings
if plot_type == 'reviews':
  for appid in tqdm(get_appids_with_reviews(), desc='Loading embeddings'):
    appids.append(appid)
    embeddings.append(get_pooled_review_embeddings_for_appid(appid))
    #embeddings.append(get_medoid_review_embeddings_for_appid(appid))
    if run_html_generation:
      html_data.append(get_json_for_appid(appid))

# Mixed embeddings
if plot_type == 'mixed':
  #for batch in get_mixed_by_appid_batched(review_weight=review_weight):
  for batch in get_exclusive_mixed_by_appid_batched(review_weight=review_weight):
    #appids.append(appid)
    batch_appids, batch_embeddings = zip(*batch)
    appids.extend(batch_appids)
    embeddings.extend(batch_embeddings)
    if run_html_generation:
      def get_html_data(appid):
        json_data = get_json_for_appid(appid)

        review_summary = get_review_summary_for_appid(appid)
        json_data['review_summary'] = review_summary

        return json_data
      html_data.extend([get_html_data(appid) for appid in batch_appids])

embeddings = np.array(embeddings)

# Step 2: Use PCA to reduce dimensionality to 50
print("Running PCA to reduce dimensionality to 50...")
pca = PCA(n_components=50, random_state=42)
embeddings_pca = pca.fit_transform(embeddings)

# Step 3: Use UMAP to reduce dimensionality to 2D
print("Running UMAP to reduce dimensionality to 2D...")
umap_reducer = umap.UMAP(n_components=2)
embeddings_2d = umap_reducer.fit_transform(embeddings_pca)


import json

def get_screenshots(input_json):
    return [screenshot_data["path_thumbnail"] for screenshot_data in input_json.get("screenshots", [])]

def get_categories(input_json):
    return [category_data["description"] for category_data in (input_json.get("genres", []) + input_json.get("categories", []))]

with open("data_mixed.js", "w") as f:
    f.write("const xs = " + json.dumps(embeddings_2d[:, 0].tolist()) + ";\n")
    f.write("const ys = " + json.dumps(embeddings_2d[:, 1].tolist()) + ";\n")
    f.write("const labels = " + json.dumps([x["name"] for x in html_data]) + ";\n")
    f.write("const appids = " + json.dumps(list(map(int, appids))) + ";\n")
    f.write("const prices = " + json.dumps([x.get("price_overview", {}).get("final_formatted","No Price") for x in html_data]) + ";\n")
    f.write("const platforms = " + json.dumps([x["platforms"] for x in html_data]) + ";\n")
    f.write("const screenshots = " + json.dumps([get_screenshots(x) for x in html_data]) + ";\n")
    f.write("const categories = " + json.dumps([get_categories(x) for x in html_data]) + ";\n")
    #f.write("const recommendations = " + json.dumps([x.get("recommendations", {}).get("total", None) for x in html_data]) + ";\n")
    f.write("const release_date = " + json.dumps([x.get("release_date", {}).get("date", "-") for x in html_data]) + ";\n")
    f.write("const total_reviews = " + json.dumps([x.get("review_summary", {}).get("total_reviews", -1) for x in html_data]) + ";\n")
    #f.write("const positive_reviews = " + json.dumps([x["review_summary"].get("positive_reviews", -1) for x in html_data]) + ";\n")
    f.write("const review_description = " + json.dumps([x.get("review_summary", {}).get("review_description", "[Unknown / Pending]") for x in html_data]) + ";\n")
    f.write("const review_score = " + json.dumps([x.get("review_summary", {}).get("review_score", -1) for x in html_data]) + ";\n")

