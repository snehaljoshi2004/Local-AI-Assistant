import time
import json
from datetime import datetime
import psutil
import statistics
import sys
from pathlib import Path

# Folder of this script, so it works no matter where it is run from
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))  # to import ollama_client from app/
import ollama_client as ollama

class EnhancedLLMBenchmark:
    def __init__(self, model_name="llama3.2:3b"):
        self.model_name = model_name
        self.results = []
        
    def get_system_stats(self):
        """RAM and CPU use of the whole laptop"""
        return {
            "ram_percent": psutil.virtual_memory().percent,
            "cpu_percent": psutil.cpu_percent(interval=0.1)
        }
    
    def benchmark_prompt(self, prompt, prompt_id, category, run_number):
        """Benchmark a single prompt"""
        
        stats_before = self.get_system_stats()
        
        # Time between pieces of text as they arrive
        chunk_times = []
        response_text = ""
        
        stream = ollama.Stream(self.model_name, prompt, {"temperature": 0})  # Deterministic for benchmarking
        for text in stream:
            chunk_times.append(time.perf_counter())
            response_text += text
        
        stats_after = self.get_system_stats()
        memory_mb, gpu_memory_mb = ollama.model_memory_mb(self.model_name)
        
        gaps = [b - a for a, b in zip(chunk_times, chunk_times[1:])]
        
        result = {
            "prompt_id": prompt_id,
            "category": category,
            "prompt": prompt[:100],
            "run": run_number,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                **stream.stats,
                "avg_chunk_gap_ms": round(statistics.mean(gaps) * 1000, 2) if gaps else None,
                "chunk_gap_std_ms": round(statistics.stdev(gaps) * 1000, 2) if len(gaps) > 1 else None,
                "model_memory_mb": memory_mb,
                "model_gpu_memory_mb": gpu_memory_mb,
                "ram_usage_before_percent": stats_before["ram_percent"],
                "ram_usage_after_percent": stats_after["ram_percent"],
                "cpu_usage_before_percent": stats_before["cpu_percent"],
                "cpu_usage_after_percent": stats_after["cpu_percent"],
            },
            "response": response_text
        }
        
        return result
    
    def run_benchmark_suite(self, prompts_file, runs_per_prompt=2):
        """Run benchmarks on all prompts"""
        
        # Load prompts
        with open(prompts_file, 'r') as f:
            suite = json.load(f)
        
        prompts = suite["prompts"]
        
        print(f"\n{'='*70}")
        print(f"ENHANCED BENCHMARK: {self.model_name}")
        print(f"Total prompts: {len(prompts)}")
        print(f"Runs per prompt: {runs_per_prompt}")
        print(f"Total runs: {len(prompts) * runs_per_prompt}")
        print(f"{'='*70}\n")
        
        # Load the model first, so loading time is not counted in the first run
        ollama.generate(self.model_name, "Hi", {"num_predict": 1})
        
        all_results = []
        
        for idx, prompt_data in enumerate(prompts, 1):
            prompt_text = prompt_data["prompt"]
            prompt_id = prompt_data["id"]
            category = prompt_data["category"]
            
            print(f"[{idx}/{len(prompts)}] {category.upper()}: {prompt_id}")
            
            for run in range(runs_per_prompt):
                result = self.benchmark_prompt(prompt_text, prompt_id, category, run+1)
                all_results.append(result)
                
                # Print progress
                tps = result["metrics"]["tokens_per_second"]
                ttft = result["metrics"]["time_to_first_token_ms"]
                tokens = result["metrics"]["tokens_generated"]
                print(f"  Run {run+1}: {tps} tok/s, TTFT={ttft}ms, {tokens} tokens")
            
            print()
        
        return all_results
    
    def save_results(self, results, output_dir=BASE_DIR / "results"):
        """Save results with analysis"""
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save raw results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{output_dir}/phase1_{self.model_name.replace(':', '_')}_{timestamp}.json"
        
        output = {
            "model": self.model_name,
            "timestamp": timestamp,
            "total_runs": len(results),
            "results": results
        }
        
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)
        
        # Generate summary
        summary = self.generate_summary(results)
        summary_file = f"{output_dir}/summary_{timestamp}.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n Raw results: {filename}")
        print(f" Summary: {summary_file}")
        
        return filename, summary_file
    
    def generate_summary(self, results):
        """Generate summary statistics"""
        
        # Overall stats
        tps_values = [r["metrics"]["tokens_per_second"] for r in results if r["metrics"]["tokens_per_second"]]
        ttft_values = [r["metrics"]["time_to_first_token_ms"] for r in results if r["metrics"]["time_to_first_token_ms"]]
        token_counts = [r["metrics"]["tokens_generated"] for r in results]
        
        # Category breakdown
        categories = {}
        for r in results:
            cat = r["category"]
            if cat not in categories:
                categories[cat] = {"tps": [], "ttft": [], "tokens": []}
            if r["metrics"]["tokens_per_second"]:
                categories[cat]["tps"].append(r["metrics"]["tokens_per_second"])
            categories[cat]["ttft"].append(r["metrics"]["time_to_first_token_ms"])
            categories[cat]["tokens"].append(r["metrics"]["tokens_generated"])
        
        summary = {
            "overall": {
                "avg_tokens_per_second": round(statistics.mean(tps_values), 2),
                "std_tokens_per_second": round(statistics.stdev(tps_values), 2) if len(tps_values) > 1 else 0,
                "min_tokens_per_second": round(min(tps_values), 2),
                "max_tokens_per_second": round(max(tps_values), 2),
                "avg_time_to_first_token_ms": round(statistics.mean(ttft_values), 2),
                "avg_tokens_generated": round(statistics.mean(token_counts), 1),
                "total_runs": len(results)
            },
            "by_category": {}
        }
        
        for cat, data in categories.items():
            summary["by_category"][cat] = {
                "avg_tokens_per_second": round(statistics.mean(data["tps"]), 2),
                "avg_time_to_first_token_ms": round(statistics.mean([x for x in data["ttft"] if x]), 2),
                "avg_tokens_generated": round(statistics.mean(data["tokens"]), 1),
                "num_runs": len(data["tps"])
            }
        
        return summary

if __name__ == "__main__":
    benchmark = EnhancedLLMBenchmark(model_name="llama3.2:3b")
    results = benchmark.run_benchmark_suite(BASE_DIR / "prompts" / "test_suite.json", runs_per_prompt=2)
    benchmark.save_results(results)