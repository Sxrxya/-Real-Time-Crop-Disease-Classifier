import argparse
import time
import requests
import concurrent.futures
import numpy as np

DEFAULT_QUERIES = [
    "Tomato leaves have concentric rings in brown spots",
    "Potato leaves rotting with black patches and white fuzzy mold in wet weather",
    "Corn leaves covered in small reddish brown powdery pustules spots",
    "Rice leaves showing diamond shaped spindle lesions with gray centers",
    "White powdery dusting coating leaf surface like flour on cucumber squash",
    "Cotton leaves curling upward thickening veins enation outgrowths",
    "Older lower leaves turning pale yellow while top leaves remain green",
    "Small green black insects clustered on underside of leaf soft stem honeydew sticky"
]

def send_chat_request(url, query):
    start = time.time()
    try:
        response = requests.post(url, json={"message": query}, timeout=10)
        latency = (time.time() - start) * 1000
        if response.status_code == 200:
            return latency, True, response.json().get('intent')
        else:
            return latency, False, None
    except Exception as e:
        latency = (time.time() - start) * 1000
        return latency, False, str(e)

def run_load_test(url, concurrency, total_requests):
    print(f"\n==================================================")
    print(f"       CONCURRENT LOAD TEST BENCHMARK")
    print(f"==================================================")
    print(f" Target API Endpoint : {url}")
    print(f" Concurrency Level   : {concurrency} workers")
    print(f" Total Requests      : {total_requests}")
    print(f"--------------------------------------------------")
    
    latencies = []
    successes = 0
    failures = 0
    intents_count = {}

    start_total = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for i in range(total_requests):
            q = DEFAULT_QUERIES[i % len(DEFAULT_QUERIES)]
            futures.append(executor.submit(send_chat_request, url, q))

        for future in concurrent.futures.as_completed(futures):
            latency, success, intent = future.result()
            latencies.append(latency)
            if success:
                successes += 1
                intents_count[intent] = intents_count.get(intent, 0) + 1
            else:
                failures += 1

    total_duration = time.time() - start_total
    
    avg_latency = np.mean(latencies) if latencies else 0
    median_latency = np.median(latencies) if latencies else 0
    p95_latency = np.percentile(latencies, 95) if latencies else 0
    p99_latency = np.percentile(latencies, 99) if latencies else 0
    throughput = total_requests / total_duration if total_duration > 0 else 0

    print(f"\n================ LOAD TEST RESULTS ================")
    print(f" Execution Duration  : {total_duration:.2f} seconds")
    print(f" Successful Requests : {successes} ({successes/total_requests*100:.1f}%)")
    print(f" Failed Requests     : {failures} ({failures/total_requests*100:.1f}%)")
    print(f" Throughput          : {throughput:.2f} req/sec")
    print(f" Average Latency     : {avg_latency:.2f} ms")
    print(f" Median Latency (P50): {median_latency:.2f} ms")
    print(f" 95th Percentile     : {p95_latency:.2f} ms")
    print(f" 99th Percentile     : {p99_latency:.2f} ms")
    print(f"==================================================\n")

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "duration_seconds": round(total_duration, 2),
        "success_rate_pct": round((successes / total_requests) * 100, 2),
        "throughput_rps": round(throughput, 2),
        "avg_latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2)
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Concurrent Load Test for Crop Disease Chatbot API")
    parser.add_argument("--url", default="http://127.0.0.1:5000/api/chat", help="Target API URL")
    parser.add_argument("--concurrency", type=int, default=20, help="Number of concurrent worker threads")
    parser.add_argument("--requests", type=int, default=100, help="Total number of requests")
    
    args = parser.parse_args()
    run_load_test(args.url, args.concurrency, args.requests)
