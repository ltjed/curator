#!/usr/bin/env python3
"""
Data Sampler Utility

A modular utility for sampling and displaying entries from data folders
in a human-readable format. Supports both compressed and uncompressed
JSONL files, with flexible sampling strategies.

Philosophy:
- Quality-First: Ensures data integrity during sampling
- Modular & Extensible: Easy to add new sampling strategies and formats
- Memory-Efficient: Streams data rather than loading everything
"""

import json
import gzip
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Generator
from enum import Enum
import textwrap
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.json import JSON
from rich import print as rprint


class SamplingStrategy(Enum):
    """Sampling strategy options"""
    RANDOM = "random"
    SEQUENTIAL = "sequential"
    FIRST = "first"
    LAST = "last"


class DataSampler:
    """
    A flexible data sampler for exploring dataset contents.
    
    Supports:
    - Compressed (.gz) and uncompressed JSONL files
    - Multiple sampling strategies
    - Rich formatting for human-readable output
    """
    
    def __init__(self, data_path: Union[str, Path], verbose: bool = False):
        """
        Initialize the data sampler.
        
        Args:
            data_path: Path to data directory or file
            verbose: Enable verbose output
        """
        self.data_path = Path(data_path)
        self.verbose = verbose
        self.console = Console()
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {self.data_path}")
    
    def _find_data_files(self) -> List[Path]:
        """
        Find all JSONL files (compressed or uncompressed) in the data path.
        
        Returns:
            List of Path objects for data files
        """
        if self.data_path.is_file():
            return [self.data_path]
        
        # Find all JSONL files recursively
        jsonl_files = list(self.data_path.rglob("*.jsonl"))
        jsonl_gz_files = list(self.data_path.rglob("*.jsonl.gz"))
        
        all_files = sorted(jsonl_files + jsonl_gz_files)
        
        if self.verbose:
            self.console.print(f"[cyan]Found {len(all_files)} data files[/cyan]")
        
        return all_files
    
    def _read_jsonl_file(self, file_path: Path) -> Generator[Dict[str, Any], None, None]:
        """
        Read entries from a JSONL file (compressed or uncompressed).
        
        Args:
            file_path: Path to the JSONL file
            
        Yields:
            Dictionary entries from the file
        """
        opener = gzip.open if file_path.suffix == '.gz' else open
        
        with opener(file_path, 'rt', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    if self.verbose:
                        self.console.print(f"[yellow]Warning: Failed to parse line {line_num} in {file_path}: {e}[/yellow]")
    
    def _count_entries(self, file_path: Path) -> int:
        """
        Count the number of entries in a file.
        
        Args:
            file_path: Path to the JSONL file
            
        Returns:
            Number of entries
        """
        count = 0
        for _ in self._read_jsonl_file(file_path):
            count += 1
        return count
    
    def sample(
        self,
        n: int = 5,
        strategy: SamplingStrategy = SamplingStrategy.RANDOM,
        seed: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Sample entries from the data files.
        
        Args:
            n: Number of entries to sample
            strategy: Sampling strategy to use
            seed: Random seed for reproducibility
            
        Returns:
            List of sampled entries
        """
        if seed is not None:
            random.seed(seed)
        
        files = self._find_data_files()
        if not files:
            raise ValueError(f"No data files found in {self.data_path}")
        
        all_entries = []
        file_info = []
        
        # Collect entries with file information
        for file_path in files:
            for entry in self._read_jsonl_file(file_path):
                entry_with_source = entry.copy()
                entry_with_source['_source_file'] = str(file_path.relative_to(self.data_path.parent))
                all_entries.append(entry_with_source)
                file_info.append(file_path)
        
        if not all_entries:
            raise ValueError("No valid entries found in data files")
        
        # Apply sampling strategy
        if strategy == SamplingStrategy.RANDOM:
            n = min(n, len(all_entries))
            sampled = random.sample(all_entries, n)
        elif strategy == SamplingStrategy.SEQUENTIAL:
            sampled = all_entries[:n]
        elif strategy == SamplingStrategy.FIRST:
            sampled = all_entries[:n]
        elif strategy == SamplingStrategy.LAST:
            sampled = all_entries[-n:]
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")
        
        if self.verbose:
            self.console.print(f"[green]Sampled {len(sampled)} entries from {len(all_entries)} total[/green]")
        
        return sampled
    
    def display_entries(
        self,
        entries: List[Dict[str, Any]],
        format: str = "rich",
        max_text_length: int = 500
    ) -> None:
        """
        Display sampled entries in a human-readable format.
        
        Args:
            entries: List of entries to display
            format: Display format ('rich', 'json', 'table')
            max_text_length: Maximum length for text fields
        """
        if format == "json":
            for i, entry in enumerate(entries, 1):
                print(f"\n--- Entry {i} ---")
                print(json.dumps(entry, indent=2))
        
        elif format == "table":
            # Create a table view for structured comparison
            if not entries:
                return
            
            # Get all unique keys
            all_keys = set()
            for entry in entries:
                all_keys.update(entry.keys())
            
            table = Table(title="Data Sample", show_lines=True)
            table.add_column("Index", style="cyan", no_wrap=True)
            
            # Add columns for common fields
            for key in sorted(all_keys):
                table.add_column(key, overflow="fold")
            
            # Add rows
            for i, entry in enumerate(entries, 1):
                row = [str(i)]
                for key in sorted(all_keys):
                    value = entry.get(key, "")
                    if isinstance(value, str) and len(value) > max_text_length:
                        value = value[:max_text_length] + "..."
                    elif isinstance(value, (dict, list)):
                        value = json.dumps(value, indent=2)
                        if len(value) > max_text_length:
                            value = value[:max_text_length] + "..."
                    # Escape any markup characters for Rich display
                    value_str = str(value).replace('[', '\\[').replace(']', '\\]')
                    row.append(value_str)
                table.add_row(*row)
            
            self.console.print(table)
        
        else:  # rich format (default)
            for i, entry in enumerate(entries, 1):
                # Prepare entry for display
                display_entry = {}
                for key, value in entry.items():
                    if isinstance(value, str) and len(value) > max_text_length:
                        display_entry[key] = value[:max_text_length] + "..."
                    else:
                        display_entry[key]  = value
                
                # Extract key information for panel title
                source_file = entry.get('_source_file', 'Unknown')
                entry_id = entry.get('id', entry.get('_id', f'Entry {i}'))
                
                panel = Panel(
                    JSON(json.dumps(display_entry, indent=2)),
                    title=f"[bold cyan]{entry_id}[/bold cyan] from {source_file}",
                    border_style="blue"
                )
                self.console.print(panel)
                
                if i < len(entries):
                    self.console.print()  # Add spacing between entries
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the data files.
        
        Returns:
            Dictionary with statistics
        """
        files = self._find_data_files()
        
        stats = {
            "total_files": len(files),
            "file_types": {},
            "total_entries": 0,
            "files": []
        }
        
        for file_path in files:
            ext = ''.join(file_path.suffixes)
            stats["file_types"][ext] = stats["file_types"].get(ext, 0) + 1
            
            entry_count = self._count_entries(file_path)
            stats["total_entries"] += entry_count
            
            stats["files"].append({
                "path": str(file_path.relative_to(self.data_path.parent)),
                "entries": entry_count,
                "size_bytes": file_path.stat().st_size
            })
        
        return stats


def main():
    """Command-line interface for the data sampler."""
    parser = argparse.ArgumentParser(
        description="Sample and display entries from data folders",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
            # Sample 5 random entries from CVE data
            python utils/data_sampler.py data/cve_data
            
            # Sample first 10 entries sequentially
            python utils/data_sampler.py data/cve_data -n 10 -s sequential
            
            # Display as JSON with verbose output
            python utils/data_sampler.py data/cve_data -f json -v
            
            # Get statistics about the dataset
            python utils/data_sampler.py data/cve_data --stats
        """)
    )
    
    parser.add_argument(
        "data_path",
        type=str,
        help="Path to data directory or file"
    )
    
    parser.add_argument(
        "-n", "--num-samples",
        type=int,
        default=5,
        help="Number of entries to sample (default: 5)"
    )
    
    parser.add_argument(
        "-s", "--strategy",
        type=str,
        choices=[s.value for s in SamplingStrategy],
        default=SamplingStrategy.RANDOM.value,
        help="Sampling strategy (default: random)"
    )
    
    parser.add_argument(
        "-f", "--format",
        type=str,
        choices=["rich", "json", "table"],
        default="rich",
        help="Display format (default: rich)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    
    parser.add_argument(
        "--max-text-length",
        type=int,
        default=500,
        help="Maximum length for text fields (default: 500)"
    )
    
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show statistics about the dataset instead of sampling"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    try:
        sampler = DataSampler(args.data_path, verbose=args.verbose)
        
        if args.stats:
            stats = sampler.get_statistics()
            rprint(Panel(JSON(json.dumps(stats, indent=2)), title="[bold]Dataset Statistics[/bold]"))
        else:
            strategy = SamplingStrategy(args.strategy)
            entries = sampler.sample(
                n=args.num_samples,
                strategy=strategy,
                seed=args.seed
            )
            
            sampler.display_entries(
                entries,
                format=args.format,
                max_text_length=args.max_text_length
            )
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())