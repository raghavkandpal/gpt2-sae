from cache import pack


def test_pack_chunks_with_eos_and_drops_remainder():
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    # stream: 1 2 3 E 4 5 E 6 7 8 9 E  -> chunks of 4, nothing left over
    assert list(pack(docs, 4, eos=0)) == [[1, 2, 3, 0], [4, 5, 0, 6], [7, 8, 9, 0]]
    assert list(pack([[1, 2]], 4, eos=0)) == []


def test_run_exit_codes():
    # run() hard-exits, so check it in a subprocess: errors must still exit nonzero with a traceback
    import subprocess
    import sys

    def go(body):
        code = f"from cache import run\ndef main():\n    {body}\nrun(main)"
        return subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120)

    ok, bad, usage = go("print('hi')"), go("1/0"), go("raise SystemExit(2)")
    assert (ok.returncode, ok.stdout.strip()) == (0, "hi")
    assert bad.returncode == 1 and "ZeroDivisionError" in bad.stderr
    assert usage.returncode == 2
