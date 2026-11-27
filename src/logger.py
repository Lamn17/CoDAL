import logging
from typing import Any, Dict, List, Optional

from rich.align import Align
from rich.box import DOUBLE, HEAVY, MINIMAL, ROUNDED
from rich.console import Console
from rich.highlighter import RegexHighlighter
from rich.logging import RichHandler
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme
from rich.tree import Tree


class NumberOnlyHighlighter(RegexHighlighter):
    base_style = ""
    highlights = [r"(?P<number>\b\d+(?:\.\d+)?%?\b)"]


_custom_theme = Theme(
    {
        "number": "bold cyan",
        "success": "bold green",
        "metric.name": "white",
        "metric.value": "white",
        "metric.good": "white",
        "metric.bad": "white",
    }
)

_console = Console(
    theme=_custom_theme,
    width=300,
)

_ICONS = {
    "debug": "🔍",
    "info": "ℹ️ ",
    "warning": "⚠️ ",
    "error": "❌",
    "critical": "🔥",
    "success": "✅",
    "start": "🚀",
    "end": "🏁",
    "config": "⚙️ ",
    "model": "🧠",
    "data": "📊",
    "train": "🏋️",
    "eval": "📈",
    "save": "💾",
    "load": "📂",
    "time": "⏱️ ",
    "epoch": "🔄",
    "best": "🏆",
    "checkpoint": "📍",
    "round": "🎯",
}


class RichLogger:
    def __init__(self, name: str = "novamix"):
        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.DEBUG)
        self._logger.handlers = []
        self._logger.propagate = False
        self._console = _console
        self._show_icons = False
        self._highlighter = NumberOnlyHighlighter()

    def _setup_handler(self, level: int) -> None:
        self._logger.handlers = []
        handler = RichHandler(
            console=self._console,
            show_time=True,
            show_level=True,
            show_path=False,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
            markup=False,
            log_time_format="[%H:%M:%S]",
            highlighter=self._highlighter,
            keywords=[],
        )
        handler.setLevel(level)
        self._logger.addHandler(handler)
        self._logger.setLevel(level)
        self._logger.propagate = False

    def _icon(self, key: str) -> str:
        if not self._show_icons:
            return ""
        return _ICONS.get(key, "") + " "

    def debug(self, msg: str, *args, **kwargs) -> None:
        self._logger.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args, **kwargs) -> None:
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs) -> None:
        self._logger.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args, **kwargs) -> None:
        self._logger.critical(msg, *args, **kwargs)

    def exception(self, msg: str, *args, **kwargs) -> None:
        self._logger.exception(msg, *args, **kwargs)

    def success(self, msg: str) -> None:
        self._console.print(f"[bold green]{self._icon('success')}[/bold green][green]{msg}[/green]")

    def section(self, title: str, icon_key: str = "info") -> None:
        icon = self._icon(icon_key)
        self._console.print()
        self._console.print(Rule(f"[bold cyan]{icon}{title}[/bold cyan]", style="cyan", align="left"))

    def metrics(self, metrics_dict: Dict[str, Any], title: str = "Metrics", highlight_best: Optional[str] = None) -> None:
        table = Table(
            title=f"[bold]{title}[/bold]",
            box=ROUNDED,
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
            padding=(0, 1),
        )
        table.add_column("Metric", style="cyan", justify="right")
        table.add_column("Value", style="bold white", justify="left")
        for key, value in metrics_dict.items():
            formatted_value = f"{value:.4f}" if isinstance(value, float) else str(value)
            if highlight_best and key == highlight_best:
                formatted_value = f"[bold green]★ {formatted_value}[/bold green]"
            table.add_row(key, formatted_value)
        self._console.print(table)

    def config_table(self, config: Dict[str, Any], title: str = "Configuration") -> None:
        table = Table(
            title=f"[bold]{self._icon('config')}{title}[/bold]",
            box=MINIMAL,
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
        )
        table.add_column("Parameter", style="magenta", justify="right")
        table.add_column("Value", style="white", justify="left")
        for key, value in config.items():
            if isinstance(value, dict):
                value_str = "{...}"
            elif isinstance(value, list) and len(value) > 5:
                value_str = f"[{len(value)} items]"
            else:
                value_str = str(value)
            table.add_row(key, value_str)
        self._console.print(table)

    def comparison_table(self, rows: List[Dict[str, Any]], columns: List[str], title: str = "Results") -> None:
        table = Table(
            title=f"[bold]{title}[/bold]",
            box=ROUNDED,
            show_header=True,
            header_style="bold blue",
        )
        for col in columns:
            table.add_column(col, justify="center")
        for row in rows:
            values = []
            for col in columns:
                val = row.get(col, "-")
                if isinstance(val, float):
                    val = f"{val:.4f}"
                values.append(str(val))
            table.add_row(*values)
        self._console.print(table)


logger = RichLogger()


def setup_logging(debug: bool = False, no_color: bool = False) -> None:
    level = logging.DEBUG if debug else logging.INFO
    if no_color:
        plain_console = Console(
            no_color=True,
            width=300,
        )
        logger._console = plain_console
    logger._setup_handler(level)
