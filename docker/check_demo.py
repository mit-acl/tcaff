"""Read the "Final results" that demo/demo.py printed and judge criterion C1."""
import re
import sys

MAX_M, MAX_DEG = 0.65, 3.5


def main():
    """Exit code 0 if all pairs are aligned and the mean errors are inside the bounds."""
    with open(sys.argv[1], encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    if "Alignment failed for at least one robot" in text:
        print("[C1] at least one robot pair was never aligned: FAIL")
        return 1
    tr = re.search(r"average translation error \(m\): ([0-9.eE+-]+)", text)
    ro = re.search(r"average rotation error \(deg\): ([0-9.eE+-]+)", text)
    if not tr or not ro:
        print("[C1] demo.py gave no final results: FAIL")
        return 1
    m, deg = float(tr.group(1)), float(ro.group(1))
    ok = m <= MAX_M and deg <= MAX_DEG
    print(f"[C1] demo.py: mean error {m:.3f} m, {deg:.2f} deg over 12 robot pairs "
          f"(bounds {MAX_M} m, {MAX_DEG} deg; paper, real data: 0.43 m, 2.3 deg): "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
