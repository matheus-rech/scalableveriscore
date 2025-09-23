# Copyright (c) Meta Platforms, Inc. and affiliates.

import aiohttp
import asyncio
import os
import json
import random
from contextlib import nullcontext
from sqlitedict import SqliteDict
from filelock import FileLock
from cluster.environment import get_world_size


class SearchAPI():
    def __init__(self, data_dir="./data", throw_exception_on_error=False):
        # invariant variables
        self.serper_key = os.getenv("SERPER_KEY_PRIVATE")
        self.url = "https://google.serper.dev/search"
        self.headers = {'X-API-KEY': self.serper_key,
                        'Content-Type': 'application/json'}
        # cache related
        self.cache_file = os.path.join(data_dir, "cache/search_cache.sqlite")
        self.cache_lock = FileLock(self.cache_file + ".lock")
        with self.cache_lock:
            self.cache_dict = SqliteDict(
                self.cache_file, encode=json.dumps, decode=json.loads, autocommit=True
            )
        self.add_n = 0
        self.save_interval = 10
        self.throw_exception_on_error = throw_exception_on_error
        self.num_retries = 5

    def get_snippets(self, claim_lst):
        return asyncio.run(self.async_get_snippets(claim_lst))

    async def async_get_snippets(self, claim_lst):
        text_claim_snippets_dict = {}
        # limit rate based on the number of SLURM workers
        rate = max(1, 100 // get_world_size())
        sem = asyncio.Semaphore(rate)
        tasks = [self.async_get_search_res(query, semaphore=sem) for query in claim_lst]
        results = await asyncio.gather(*tasks)
        for query, search_result in zip(claim_lst, results, strict=True):
            # search_result = self.get_search_res(query)
            if "statusCode" in search_result:  # and search_result['statusCode'] == 403:
                print(search_result['message'])
                exit()
            if "organic" in search_result:
                organic_res = search_result["organic"]
            else:
                organic_res = []

            search_res_lst = []
            for item in organic_res:
                title = item["title"] if "title" in item else ""
                snippet = item["snippet"] if "snippet" in item else ""
                link = item["link"] if "link" in item else ""

                search_res_lst.append({"title": title,
                                       "snippet": snippet,
                                       "link": link})
            text_claim_snippets_dict[query] = search_res_lst
        return text_claim_snippets_dict

    async def async_get_search_res(self, query, semaphore = None):
        semaphore = semaphore or nullcontext()
        # check if prompt is in cache; if so, return from cache
        cache_key = query.strip()
        with self.cache_lock:
            if cache_key in self.cache_dict:
                return self.cache_dict[cache_key]

        payload = json.dumps({"q": query})
        backoff = random.uniform(1.0, 3.0)
        for attempt in range(self.num_retries):
            try:
                async with (
                    semaphore,
                    aiohttp.ClientSession() as session,
                    session.post(self.url, data=payload, headers=self.headers) as response,
                ):
                    if response.status == 200:
                        response_json = await response.json()
                        # update cache
                        with self.cache_lock:
                            self.cache_dict[cache_key] = response_json
                        self.add_n += 1
                        return response_json
                    else:
                        print(f"Error querying Serper: {response.status}: {response.reason}")
                        raise aiohttp.ClientError(f"{response.status}: {response.reason}")
            except aiohttp.ClientError as e:
                print(f"Serper error {e}, retrying attempt #{attempt+1}...")
                await asyncio.sleep(backoff * (2 ** attempt))
            except asyncio.TimeoutError as e:
                print(f"Serper timeout error {e}, retrying attempt #{attempt+1}...")
                await asyncio.sleep(backoff * (2 ** attempt))

        if self.throw_exception_on_error:
            raise RuntimeError(f"Serper search failed after {self.num_retries} retries! Query: {query}")
        print(f"Serper search failed after {self.num_retries} retries, empty result returned! Query: {query}")
        return {}
