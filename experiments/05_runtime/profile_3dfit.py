"""Profile one representative 3DFIT call from each real dataset."""

from __future__ import annotations

import cProfile
import itertools
import pstats

import run_experiment as runtime


def show(label, call):
    profiler = cProfile.Profile()
    profiler.enable()
    call()
    profiler.disable()
    print(f"\n{label}")
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(18)


def main():
    config = runtime.load_config()
    audio = next(itertools.islice(runtime.audio_records(config["loudspeaker"]), 7, None))
    beam = next(runtime.beam_records(config["xjtu_beam"]))
    show("Loudspeaker 200 Hz", audio[4]["3DFIT"])
    show("XJTU beam", beam[4]["3DFIT"])


if __name__ == "__main__":
    main()
