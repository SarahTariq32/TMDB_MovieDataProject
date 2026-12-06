"""Collect the Person 1 dataset from the TMDB v3 API."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile


def fetch(token, endpoint, **params):
    url = 'https://api.themoviedb.org/3/' + endpoint
    if params:
        url += '?' + urlencode(params)
    request = Request(url, headers={
        'Authorization': f'Bearer {token}', 'Accept': 'application/json',
    })
    for attempt in range(5):
        delay = 2 ** attempt
        try:
            with urlopen(request, timeout=35) as response:
                raw = response.read()
            return raw, json.loads(raw)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            retry_after = error.headers.get('Retry-After', '')
            if retry_after.isdigit():
                delay = max(delay, int(retry_after))
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(delay)


def names(items, field):
    return '|'.join(item[field] for item in items)


def movie_row(movie):
    released = date.fromisoformat(movie['release_date'])
    credits = movie['credits']
    return {
        'tmdb_id': movie['id'],
        'title': movie['title'],
        'release_date': released.isoformat(),
        'release_year': released.year,
        'release_month': released.month,
        'original_language': movie['original_language'],
        'genres': names(movie['genres'], 'name'),
        'production_countries': names(movie['production_countries'], 'iso_3166_1'),
        'production_company_count': len(movie['production_companies']),
        'directors': names(
            (person for person in credits['crew'] if person['job'] == 'Director'),
            'name',
        ),
        'top_cast': names(sorted(credits['cast'], key=lambda person: person['order'])[:3], 'name'),
        'adult': movie['adult'],
        'in_collection': movie['belongs_to_collection'] is not None,
        'runtime_minutes': movie['runtime'],
        'budget_usd': movie['budget'],
        'revenue_usd': movie['revenue'],
        'popularity': movie['popularity'],
        'vote_average': movie['vote_average'],
        'vote_count': movie['vote_count'],
    }


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(output, as_of, token):
    output.mkdir(parents=True, exist_ok=True)
    movies, identifiers, yearly_log = [], [], []
    seen = set()

    def details(movie_id):
        return fetch(token, f'movie/{movie_id}', language='en-US',
                     append_to_response='credits')

    with ZipFile(output / 'tmdb_raw.zip', 'w', ZIP_DEFLATED) as archive, \
            ThreadPoolExecutor(max_workers=6) as pool:
        for year in range(2016, 2027):
            start = date(year, 1, 1).isoformat()
            end = min(date(year, 12, 31), as_of).isoformat()
            params = {
                'primary_release_date.gte': start, 'primary_release_date.lte': end,
                'sort_by': 'vote_count.desc', 'include_adult': 'false',
                'include_video': 'false', 'language': 'en-US',
            }
            pages = []
            count, page, duplicates, unsuitable = 0, 1, 0, 0
            checked = set()
            while count < 100 and start <= end:
                raw, discovery = fetch(token, 'discover/movie', **params, page=page)
                archive.writestr(f'discover/{year}/page_{page:03}.json', raw)
                pages.append({
                    'page': page, 'total_pages': discovery['total_pages'],
                    'total_results': discovery['total_results'],
                    'page_results': len(discovery['results']),
                })
                candidates = []
                for result in discovery['results']:
                    movie_id = result['id']
                    if movie_id in seen or movie_id in checked:
                        duplicates += 1
                        continue
                    checked.add(movie_id)
                    candidates.append(movie_id)

                # Consume results in Discover order even if requests finish out of order.
                offset = 0
                while offset < len(candidates) and count < 100:
                    batch = candidates[offset:offset + min(6, 100 - count)]
                    offset += len(batch)
                    for movie_id, (raw, movie) in zip(batch, pool.map(details, batch)):
                        if movie['id'] != movie_id:
                            raise ValueError(f'Details ID mismatch for {movie_id}')
                        archive.writestr(f'details/{year}/{movie_id}.json', raw)
                        release = movie.get('release_date') or ''
                        if not start <= release <= end or movie['adult'] or movie['video']:
                            unsuitable += 1
                            continue
                        movies.append(movie_row(movie))
                        identifiers.append({'release_year': year, 'tmdb_id': movie_id,
                                            'discover_page': page})
                        seen.add(movie_id)
                        count += 1
                if page >= min(discovery['total_pages'], 500) or not discovery['results']:
                    break
                page += 1
            yearly_log.append({
                'year': year, 'filters': params, 'pages': pages, 'selected': count,
                'duplicate_ids_skipped': duplicates, 'unsuitable_details': unsuitable,
            })
            print(f'{year}: {count} movies from {len(pages)} Discover pages', flush=True)

    write_csv(output / 'tmdb_movies.csv', movies, list(movies[0]))
    write_csv(output / 'tmdb_movie_ids.csv', identifiers,
              ['release_year', 'tmdb_id', 'discover_page'])
    log = {'collection_date': as_of.isoformat(), 'years': yearly_log}
    (output / 'tmdb_collection_log.json').write_text(
        json.dumps(log, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True)
    parser.add_argument('--output', type=Path, default=Path('tmdb_data'))
    args = parser.parse_args()
    token = os.environ.get('TMDB_READ_ACCESS_TOKEN', '').strip()
    if not token:
        parser.error('Set TMDB_READ_ACCESS_TOKEN in the process environment.')
    collect(args.output, args.as_of, token)
