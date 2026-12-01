"""Run EDA stages; add --with-rpm for RPM visualization, insights, and the report."""
import subprocess
import sys
from pathlib import Path
from common import raw_argument, resolve_raw
import stage1_validation
import stage2_eda
import stage3_preprocessing
import stage4_visualization
import stage5_patterns


def main():
    parser = raw_argument(__doc__)
    parser.add_argument("--with-rpm", action="store_true", help="Build RPM visualizations, insights, and the verified report")
    parser.add_argument("--exploratory-grouping", action="store_true", help="Add optional descriptive grouping with --with-rpm")
    args = parser.parse_args()
    if args.exploratory_grouping and not args.with_rpm:
        parser.error("--exploratory-grouping requires --with-rpm")
    raw = resolve_raw(args.raw)
    for module in (stage1_validation, stage2_eda, stage3_preprocessing,
                   stage4_visualization, stage5_patterns):
        module.run(raw)
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root/"src/verify_results.py"), "--raw", str(raw)], check=True)
    if args.with_rpm:
        grouping = ["--exploratory-grouping"] if args.exploratory_grouping else []
        for script, extra in [("stage6_rpm_visualization.py", ["--raw", str(raw)]),
                              ("stage7_rpm_insight.py", grouping), ("build_ieee_report.py", []),
                              ("verify_rpm_results.py", [])]:
            subprocess.run([sys.executable, "-B", str(root/"src"/script), *extra], check=True, cwd=root)
        print("SELESAI: EDA, visualisasi RPM, analisis pola, dan laporan IEEE.", flush=True)
    else:
        print("SELESAI: tahap 1–5. Gunakan --with-rpm untuk analisis dan laporan lengkap.")


if __name__ == "__main__":
    main()
