"""Command-line interface for brain_viewer.

Two subcommands:

    brain-viewer rois --atlas aal116 --input salient_rois.txt --output rois.png
    brain-viewer edges --atlas cc200 --input salient_edges.txt --output edges.png

Both support ``--interactive`` to produce an interactive HTML view instead
of a static image, and ``--title`` to set a plot title.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from brain_viewer.atlases import get_atlas
from brain_viewer.viz import plot_salient_edges, plot_salient_rois


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brain-viewer",
        description=(
            "Visualize salient brain ROIs and functional connections "
            "on the AAL116 or CC200 brain atlas."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- rois subcommand ---------------------------------------------
    rois_parser = subparsers.add_parser(
        "rois",
        help="Visualize a set of salient brain ROIs (region highlight view).",
    )
    rois_parser.add_argument(
        "--atlas",
        choices=["aal116", "cc200"],
        required=True,
        help="Brain atlas to use.",
    )
    rois_parser.add_argument(
        "--input",
        required=True,
        help=(
            "Salient ROI indices: path to a text file, or an inline "
            "comma/space-separated list of 1-based indices."
        ),
    )
    rois_parser.add_argument(
        "--output",
        default=None,
        help="Output file path for the static plot (e.g. rois.png). "
        "Ignored with --interactive (prints HTML view path instead).",
    )
    rois_parser.add_argument(
        "--title", default=None, help="Optional plot title."
    )
    rois_parser.add_argument(
        "--node-color", default="crimson", help="Color for highlighted ROI markers."
    )
    rois_parser.add_argument(
        "--node-size", type=float, default=60, help="Marker size for ROI nodes."
    )
    rois_parser.add_argument(
        "--display-mode",
        default="ortho",
        help="Glass-brain display mode (ortho, x, y, z, lyrz, ...).",
    )
    rois_parser.add_argument(
        "--interactive",
        action="store_true",
        help="Produce an interactive HTML view instead of a static image.",
    )
    rois_parser.add_argument(
        "--show-labels",
        action="store_true",
        help="Annotate each plotted ROI with its atlas region name "
        "(static plots only).",
    )
    rois_parser.add_argument(
        "--label-fontsize",
        type=float,
        default=7,
        help="Font size for ROI name annotations (default: 7).",
    )
    rois_parser.add_argument(
        "--dpi",
        type=float,
        default=300,
        help="Resolution (dots per inch) for the saved static plot "
        "(default: 300, suitable for publication figures).",
    )
    rois_parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory for cached atlas data (default: ./.brain_viewer_cache).",
    )

    # --- edges subcommand ---------------------------------------------
    edges_parser = subparsers.add_parser(
        "edges",
        help="Visualize salient functional connections from an N x N matrix.",
    )
    edges_parser.add_argument(
        "--atlas",
        choices=["aal116", "cc200"],
        required=True,
        help="Brain atlas to use.",
    )
    edges_parser.add_argument(
        "--input",
        required=True,
        help="Path to a text file containing the N x N salient-edge matrix.",
    )
    edges_parser.add_argument(
        "--output",
        default=None,
        help="Output file path for the static plot (e.g. edges.png). "
        "Ignored with --interactive (prints HTML view path instead).",
    )
    edges_parser.add_argument(
        "--title", default=None, help="Optional plot title."
    )
    edges_parser.add_argument(
        "--node-color", default="black", help="Color for ROI node markers."
    )
    edges_parser.add_argument(
        "--node-size", type=float, default=20, help="Marker size for ROI nodes."
    )
    edges_parser.add_argument(
        "--edge-threshold",
        default=None,
        help="Edge threshold passed to nilearn (e.g. '0%%' to show all "
        "nonzero edges, or a numeric value). Defaults to '0%%'.",
    )
    edges_parser.add_argument(
        "--display-mode",
        default="ortho",
        help="Glass-brain display mode (ortho, x, y, z, lyrz, ...).",
    )
    edges_parser.add_argument(
        "--interactive",
        action="store_true",
        help="Produce an interactive HTML view instead of a static image.",
    )
    edges_parser.add_argument(
        "--show-labels",
        action="store_true",
        help="Annotate each ROI participating in a salient edge with its "
        "atlas region name (static plots only).",
    )
    edges_parser.add_argument(
        "--label-fontsize",
        type=float,
        default=7,
        help="Font size for ROI name annotations (default: 7).",
    )
    edges_parser.add_argument(
        "--dpi",
        type=float,
        default=300,
        help="Resolution (dots per inch) for the saved static plot "
        "(default: 300, suitable for publication figures).",
    )
    edges_parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory for cached atlas data (default: ./.brain_viewer_cache).",
    )

    return parser


def _run_rois(args: argparse.Namespace) -> int:
    atlas = get_atlas(args.atlas, cache_dir=args.cache_dir)

    display = plot_salient_rois(
        args.input,
        atlas,
        node_color=args.node_color,
        node_size=args.node_size,
        title=args.title,
        output_file=args.output,
        interactive=args.interactive,
        display_mode=args.display_mode,
        show_labels=args.show_labels,
        label_fontsize=args.label_fontsize,
        dpi=args.dpi,
    )

    if args.interactive:
        _handle_interactive_output(display, args.output)
    elif args.output:
        print(f"Saved ROI plot to {args.output}")
    return 0


def _run_edges(args: argparse.Namespace) -> int:
    atlas = get_atlas(args.atlas, cache_dir=args.cache_dir)

    display = plot_salient_edges(
        args.input,
        atlas,
        node_color=args.node_color,
        node_size=args.node_size,
        edge_threshold=args.edge_threshold,
        title=args.title,
        output_file=args.output,
        interactive=args.interactive,
        display_mode=args.display_mode,
        show_labels=args.show_labels,
        label_fontsize=args.label_fontsize,
        dpi=args.dpi,
    )

    if args.interactive:
        _handle_interactive_output(display, args.output)
    elif args.output:
        print(f"Saved edge plot to {args.output}")
    return 0


def _handle_interactive_output(display, output: Optional[str]) -> None:
    if output:
        out_path = Path(output)
        if out_path.suffix.lower() != ".html":
            out_path = out_path.with_suffix(".html")
        display.save_as_html(str(out_path))
        print(f"Saved interactive view to {out_path}")
    else:
        print(
            "Interactive view generated. Pass --output <file>.html to save it, "
            "or use the returned object's .open_in_browser() in a Python session."
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "rois":
            return _run_rois(args)
        if args.command == "edges":
            return _run_edges(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ValueError, IndexError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
