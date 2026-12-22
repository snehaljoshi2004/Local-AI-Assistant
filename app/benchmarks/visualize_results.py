import json
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Folder of this script, so it works no matter where it is run from
BASE_DIR = Path(__file__).resolve().parent

# Set style for better looking plots
plt.style.use('seaborn-v0_8-darkgrid')  # built into matplotlib
COLORS = plt.cm.tab10.colors

class BenchmarkVisualizer:
    def __init__(self, results_dir=BASE_DIR / "results"):
        self.results_dir = Path(results_dir)
        self.output_dir = BASE_DIR / "visualizations"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_latest_phase3_results(self):
        """Load the most recent phase3 comparison results"""
        phase3_files = list(self.results_dir.glob("phase3_comparison_*.json"))
        if not phase3_files:
            raise FileNotFoundError("No phase3 comparison results found")
        
        # file names end in the date and time of the run, so the last name is the newest
        latest = max(phase3_files, key=lambda x: x.name)
        with open(latest, 'r') as f:
            return json.load(f)
    
    def create_performance_comparison_chart(self, data):
        """Create bar chart comparing model performance"""
        models = list(data["models"].keys())
        tokens_per_sec = [data["models"][m]["overall"]["avg_tokens_per_second"] for m in models]
        
        # Clean model names for display
        display_names = [m.replace(":", "\n").upper() for m in models]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(display_names, tokens_per_sec, color=COLORS[:len(models)])
        
        # Add value labels on bars
        for bar, value in zip(bars, tokens_per_sec):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{value:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel('Tokens Per Second', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison\nHigher is Better', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(tokens_per_sec) * 1.15)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f" Saved: {self.output_dir / 'performance_comparison.png'}")
    
    def create_category_breakdown_chart(self, data):
        """Create grouped bar chart for category performance"""
        models = list(data["models"].keys())
        categories = ['factual', 'reasoning', 'coding', 'creative']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create grouped bar chart
        x = np.arange(len(categories))
        width = 0.25
        highest = 0
        
        for i, model in enumerate(models):
            by_category = data["models"][model]["by_category"]
            values = [by_category.get(cat, {}).get("avg_tokens_per_second", 0) for cat in categories]
            highest = max([highest] + values)
            
            offset = (i - len(models)/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=model.upper(), color=COLORS[i])
            
            # Add value labels
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                           f'{val:.1f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Category', fontsize=12, fontweight='bold')
        ax.set_ylabel('Tokens Per Second', fontsize=12, fontweight='bold')
        ax.set_title('Performance by Category Across Models', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([c.capitalize() for c in categories])
        ax.set_ylim(0, highest * 1.25)  # room above the bars for the legend
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'category_breakdown.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f" Saved: {self.output_dir / 'category_breakdown.png'}")
    
    def create_ttft_comparison_chart(self, data):
        """Create chart comparing Time To First Token"""
        models = list(data["models"].keys())
        ttft_values = [data["models"][m]["overall"]["avg_time_to_first_token_ms"] for m in models]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create horizontal bar chart
        y_pos = np.arange(len(models))
        bars = ax.barh(y_pos, ttft_values, color=COLORS[:len(models)])
        
        # Add value labels
        # labels just past each bar; room for them on the right
        for bar, value in zip(bars, ttft_values):
            ax.text(bar.get_width() + max(ttft_values) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{value:.0f}ms', va='center', fontsize=10, fontweight='bold')
        ax.set_xlim(0, max(ttft_values) * 1.15)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([m.upper() for m in models])
        ax.set_xlabel('Time to First Token (milliseconds)', fontsize=12, fontweight='bold')
        ax.set_title('Response Latency Comparison\nLower is Better', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'ttft_comparison.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f" Saved: {self.output_dir / 'ttft_comparison.png'}")
    
    def generate_all_charts(self):
        """Generate all visualization charts"""
        print("\n" + "="*60)
        print("GENERATING PERFORMANCE VISUALIZATIONS")
        print("="*60)
        
        # Load data
        data = self.load_latest_phase3_results()
        
        # Generate all charts
        self.create_performance_comparison_chart(data)
        self.create_category_breakdown_chart(data)
        self.create_ttft_comparison_chart(data)
        
        print(f"\n All visualizations saved to: {self.output_dir}")
        print("\n Charts generated:")
        for chart in self.output_dir.glob("*.png"):
            print(f"   - {chart.name}")

if __name__ == "__main__":
    visualizer = BenchmarkVisualizer()
    visualizer.generate_all_charts()