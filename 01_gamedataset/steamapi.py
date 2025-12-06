import requests
from requests.exceptions import JSONDecodeError
import ratelimit
import logging
from tenacity import retry, stop_after_attempt, wait_exponential
import time

# Rate limit the API calls to 200 per 5 minutes / 1 call per 1.5 seconds
@ratelimit.sleep_and_retry
@ratelimit.limits(calls=100_000, period=8400)
def call_api(url, params = {}):
    logging.debug("Calling API: " + url)
    logging.debug("Params: " + str(params))
    time.sleep(1.5) # Sleep for 1.5 seconds to avoid rate limiting
    response = requests.get(url = url, params = params)
    return response.json()

def get_game_list(api_key, starting_appid=None):
    '''
    Returns a list of all games on Steam.

    Returns:
        list: A list of dictionaries containing the appid and name of each game.
    '''
    logging.debug("Getting game list from Steam API")

    # Nov 2025 - Now requires API Key available at: https://steamcommunity.com/dev/apikey
    url = "https://api.steampowered.com/IStoreService/GetAppList/v1/"
    params = {"format": "json", "key": api_key}
    app_list = []
    last_appid = starting_appid

    while True:
        page_params = params.copy()
        if last_appid is not None:
            page_params["last_appid"] = last_appid

        response = call_api(url, params=page_params).get("response", {})
        apps = response.get("apps", [])
        app_list.extend(apps)

        if not response.get("have_more_results"):
            break

        last_appid = response.get("last_appid")
        if last_appid is None:
            logging.warning("Steam API indicated more results but no last_appid was provided.")
            break

    logging.info("Found " + str(len(app_list)) + " games in steam app list.")
    return app_list


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def get_app_details_with_retries(appid):
    return get_app_details(appid)

def get_app_details(appid):
    '''
    Returns a dictionary containing the details of a game on Steam.

    Args:
        appid (int): The appid of the game.

    Returns:
        dict: A dictionary containing the details of the game.
    '''
    logging.debug("Getting details for appid " + str(appid))
    url = "https://store.steampowered.com/api/appdetails"
    response = call_api(url, params = {"appids": appid})
    game_details = response[str(appid)]

    if game_details["success"]:
        return game_details["data"]
    else:
        logging.debug("Failed to get details for appid " + str(appid) + ". Retrying...")
        raise Exception("Failed to get details for appid " + str(appid))

# Source: https://andrew-muller.medium.com/scraping-steam-user-reviews-9a43f9e38c92
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def get_reviews_with_retries(appid, params={'json':1}):
    return get_reviews(appid, params)

def get_reviews(appid, params={'json':1}):
    url = f'https://store.steampowered.com/appreviews/{appid}'
    response = call_api(url, params)
    
    if response['success'] == 1:
        return response
    else:
        logging.warning("Failed to get reviews for appid " + str(appid) + ". Retrying...")
        raise Exception("Failed to get reviews for appid " + str(appid))

def get_app_review_summary(appid, retries=True):
    logging.debug("Getting review summary for appid " + str(appid))
    params = {
            'json' : 1,
            'review_type' : 'all',
            'purchase_type' : 'all',
            'filter': 'all',
            'num_per_page': 0,
            }
    
    if retries:
        response = get_reviews_with_retries(appid, params)
    else:
        response = get_reviews(appid, params)
    
    return response['query_summary']


def get_n_reviews(appid, n=100, retries=True, helpful_only=True, include_summary=False):
    logging.debug("Getting reviews for appid " + str(appid))
    reviews = []
    seen_rec_ids = set()
    cursor = '*'
    params = {
            'json' : 1,
            'review_type' : 'all',
            'purchase_type' : 'all'
            }
    review_summary = None
    
    if helpful_only:
        params['filter'] = 'all'
        params['day_range'] = 365 # Max value: 365
    else:
        params['filter'] = 'recent' # This will get all reviews

    while n > 0:
        params['cursor'] = cursor.encode()
        params['num_per_page'] = min(100, n)

        try:
            if retries:
                response = get_reviews_with_retries(appid, params)
            else:
                response = get_reviews(appid, params)
        except JSONDecodeError:
            # Ignore error and continue to the next app
            break
        
        if response['success'] != 1:
            # Error in response, don't continue
            break

        if include_summary and review_summary is None and response.get('query_summary'):
            review_summary = response['query_summary']

        new_reviews = 0
        for review in response['reviews']:
            if review['recommendationid'] not in seen_rec_ids:
                reviews.append(review)
                seen_rec_ids.add(review['recommendationid'])
                new_reviews += 1
        n -= new_reviews

        logging.debug("Fetched " + str(len(reviews)) + " reviews so far for appid " + str(appid))
        
        if response['cursor'] == cursor or response['cursor'] == '*': break         # Original / starting cursor value, reached end of reviews

        cursor = response['cursor']

        if len(response['reviews']) == 0: break # No reviews returned in response
        if new_reviews == 0: break              # Previous request returned all duplicates, reached end

    logging.debug("Found " + str(len(reviews)) + " reviews for appid " + str(appid))

    if include_summary:
        return reviews, review_summary
    else:
        return reviews
