import requests
import json
import ratelimit
import logging
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
import time


class AppListError(RuntimeError):
    """An app-list request failed without exposing the authenticated URL."""


# Rate limit the API calls to 200 per 5 minutes / 1 call per 1.5 seconds
@ratelimit.sleep_and_retry
@ratelimit.limits(calls=100_000, period=8400)
def call_api(url, params=None):
    logging.debug("Calling API: " + url)
    time.sleep(1.5) # Sleep for 1.5 seconds to avoid rate limiting
    response = requests.get(url=url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()

def get_game_list(api_key):
    '''
    Return the complete paginated Steam Store game list.

    Returns:
        list: A list of dictionaries containing the appid and name of each game.
    '''
    logging.debug("Getting game list from Steam API")

    # Nov 2025 - Now requires API Key available at: https://steamcommunity.com/dev/apikey
    url = "https://api.steampowered.com/IStoreService/GetAppList/v1/"
    params = {"format": "json", "key": api_key}
    app_list = []
    last_appid = None

    while True:
        page_params = params.copy()
        if last_appid is not None:
            page_params["last_appid"] = last_appid

        try:
            payload = call_api(url, params=page_params)
        except requests.RequestException as error:
            status = error.response.status_code if error.response is not None else None
            detail = f'HTTP {status}' if status is not None else type(error).__name__
            raise AppListError(f'Steam app list request failed ({detail})') from None
        response = payload.get('response') if isinstance(payload, dict) else None
        apps = response.get('apps') if isinstance(response, dict) else None
        if not isinstance(apps, list) or any(
            not isinstance(app, dict) or type(app.get('appid')) is not int or app['appid'] <= 0
            for app in apps
        ):
            raise AppListError('Steam returned an invalid app list page')
        app_list.extend(apps)

        if not response.get("have_more_results"):
            break

        next_appid = response.get('last_appid')
        if (not apps or type(next_appid) is not int or next_appid <= (last_appid or 0)
                or next_appid != apps[-1]['appid']):
            raise AppListError('Steam app list pagination did not advance')
        last_appid = next_appid

    if not app_list:
        raise AppListError('Steam returned an empty app list')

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

REVIEWS_URL = 'https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/'
FILTER_HELPFUL = 0
FILTER_RECENT = 1


def _retry_review_error(error):
    if isinstance(error, requests.HTTPError):
        return error.response is not None and (
            error.response.status_code == 429 or error.response.status_code >= 500
        )
    return isinstance(error, (requests.ConnectionError, requests.Timeout,
                              requests.exceptions.JSONDecodeError))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10),
       retry=retry_if_exception(_retry_review_error), reraise=True)
def get_reviews_with_retries(appid, params=None):
    return get_reviews(appid, params)

def get_reviews(appid, params=None):
    """Return a normalized page from Steam's public reviews service."""
    inputs = {
        'languages': ['english'],
        'review_type': 0,  # All reviews
        'purchase_type': 1,  # All purchases, including non-Steam purchases
        'filter_offtopic_activity': True,
    }
    inputs.update(params or {})
    inputs['appid'] = appid
    payload = call_api(REVIEWS_URL, {'input_json': json.dumps(inputs)})
    response = payload['response']
    if not isinstance(response, dict) or not isinstance(response.get('query_summary'), dict):
        raise ValueError(f"Invalid review response for appid {appid}")
    # Protobuf JSON may omit an empty repeated field (e.g. an app with no reviews).
    reviews = response.get('reviews', [])
    if not isinstance(reviews, list):
        raise ValueError(f"Invalid reviews for appid {appid}")
    return {**response, 'reviews': reviews}

def get_app_review_summary(appid, retries=True):
    logging.debug("Getting review summary for appid " + str(appid))
    params = {
            'filter': FILTER_RECENT,
            'num_per_page': 1,
            }
    
    if retries:
        response = get_reviews_with_retries(appid, params)
    else:
        response = get_reviews(appid, params)
    
    return response['query_summary']


def get_n_reviews(appid, n=100, retries=True, helpful_only=True, include_summary=False):
    """Fetch up to n unique reviews, preferring Helpful then filling with Recent.

    The legacy helpful_only flag now controls whether to try Helpful first;
    False fetches Recent only. Failures propagate so partial fetches are not
    mistaken for completed updates.
    """
    logging.debug("Getting reviews for appid " + str(appid))
    reviews = []
    seen_rec_ids = set()
    review_summary = None
    fetch = get_reviews_with_retries if retries else get_reviews
    filters = [FILTER_HELPFUL, FILTER_RECENT] if helpful_only else [FILTER_RECENT]

    for review_filter in filters:
        cursor = '*'
        visited_cursors = set()
        pass_rec_ids = set()
        while len(reviews) < n:
            visited_cursors.add(cursor)
            params = {
                'filter': review_filter,
                'cursor': cursor,
                'num_per_page': min(100, n - len(reviews)),
            }
            if review_filter == FILTER_HELPFUL:
                params.update(day_range=365, use_review_quality=True)
            response = fetch(appid, params)

            if include_summary and review_summary is None:
                review_summary = response['query_summary']

            page_ids = set()
            for review in response['reviews']:
                rec_id = str(review['recommendationid'])
                page_ids.add(rec_id)
                if rec_id not in seen_rec_ids and len(reviews) < n:
                    reviews.append(review)
                    seen_rec_ids.add(rec_id)

            next_cursor = response.get('cursor')
            # Use per-sort IDs here: a Recent page may consist entirely of
            # reviews already collected by Helpful, with unseen reviews later.
            if (not page_ids or not page_ids.difference(pass_rec_ids)
                    or not next_cursor or next_cursor in visited_cursors):
                break
            pass_rec_ids.update(page_ids)
            cursor = next_cursor

    logging.debug("Found " + str(len(reviews)) + " reviews for appid " + str(appid))

    if include_summary:
        return reviews, review_summary
    else:
        return reviews
