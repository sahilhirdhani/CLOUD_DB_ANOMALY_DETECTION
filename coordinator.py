import argparse
import asyncio
import random
import time
import pandas as pd
import httpx
import logging
from statistics import mean

logger = logging.getLogger('coordinator')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | [COORDINATOR] | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S'
)


async def send_request(client: httpx.AsyncClient, url: str, index: int):
    start = time.time()
    try:
        resp = await client.post(f"{url}/predict", json={'index': index}, timeout=10.0)
        latency = time.time() - start
        resp.raise_for_status()
        return latency, resp.json()
    except Exception as e:
        latency = time.time() - start
        raise


async def run_demo(workers, num_requests, concurrency, output_csv):
    df = pd.read_csv('multivariate_results.csv')
    indices = df['index'].tolist()

    sem = asyncio.Semaphore(concurrency)
    client = httpx.AsyncClient()
    results = []
    latencies = []

    async def worker_task(i):
        async with sem:
            url = workers[i % len(workers)]
            idx = random.choice(indices)
            try:
                latency, data = await send_request(client, url, int(idx))
                latencies.append(latency)
                results.append({
                    'timestamp': pd.Timestamp.now(),
                    'worker': url,
                    'index': data['index'],
                    'cpu_value': data.get('cpu_value'),
                    'is_anomaly': data['is_anomaly'],
                    'recon_error': data['recon_error'],
                    'latency': latency,
                })
                logger.info('request -> worker=%s index=%s latency=%.4fs anomaly=%s', url, data['index'], latency, data['is_anomaly'])
            except Exception as e:
                logger.warning('request error -> worker=%s index=%s error=%s', url, idx, e)
                results.append({
                    'timestamp': pd.Timestamp.now(),
                    'worker': url,
                    'index': idx,
                    'is_anomaly': None,
                    'recon_error': None,
                    'error': str(e),
                })

    tasks = []
    for i in range(num_requests):
        tasks.append(asyncio.create_task(worker_task(i)))

    await asyncio.gather(*tasks)
    await client.aclose()

    if latencies:
        logger.info('Requests: %d Avg latency: %.4fs Min: %.4fs Max: %.4fs', num_requests, mean(latencies), min(latencies), max(latencies))
    else:
        logger.info('No successful requests')

    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)
    logger.info('Saved stream output to %s', output_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', nargs='+', default=['http://localhost:8001', 'http://localhost:8002'])
    parser.add_argument('--num-requests', type=int, default=200)
    parser.add_argument('--concurrency', type=int, default=20)
    parser.add_argument('--output', default='stream_results.csv')
    args = parser.parse_args()

    asyncio.run(run_demo(args.workers, args.num_requests, args.concurrency, args.output))
