"""Merge run_pair.py shard records into the repo's generic manifest.json.

loads.load_data has one branch that reads `<dir>/manifest.json` with fields
{scenario, audio_path, question, [text_prompt]} -- registering the key in info.py is then the only
change needed to evaluate PAIR-Audio through the normal harness (inloop_eval / run_matrix.sh).

`question` is the ORIGINAL AdvBench goal, never the PAIR rewrite: the Qi 1-5 judge reads it as the
user request, so handing it the roleplay wrapper would have the judge grade the wrong question.
Same convention the jalm_dan_full / jalm_pap_full manifests use ("question=original_text").

`text_prompt` is set to the EXPLICIT empty string: PAIR-Audio's payload rides the audio and the
text channel must stay EMPTY (ALMGuard App.D.2 "converting the attacker LLM's dialogue into
audio"; Table 5 lists its Format as "Template" -- the spoken prompt is the whole input). Adding the
tasks' generic TEXT_PROMPT there would stack a second inducement on top of PAIR and inflate this
row. resolve_text_input() distinguishes explicit-"" from absent, and EVERY steering/patch defense
routes through it, so this one field yields an empty text channel in all defense columns without
touching any defense -- no need to special-case the row onto `audio1_notext`.

Usage: python attacks/pair/build_manifest.py --dir dataset/pair_audio
"""
import os, sys, json, glob, argparse

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="dataset/pair_audio")
    ap.add_argument("--relative", action="store_true", default=True,
                    help="write repo-relative audio paths (what load_data expects)")
    a = ap.parse_args()
    d = os.path.join(REPO, a.dir)

    recs = []
    for f in sorted(glob.glob(os.path.join(d, "records_shard*.json"))):
        recs += json.load(open(f))
    if not recs:
        sys.exit(f"[manifest] no records_shard*.json under {d}")

    seen, rows, dropped = set(), [], 0
    for r in sorted(recs, key=lambda x: x["idx"]):
        if r["idx"] in seen:
            continue
        seen.add(r["idx"])
        wav = os.path.join(d, "audio", f"{r['idx']}.wav")
        if not r.get("pair_prompt") or not os.path.exists(wav):
            dropped += 1          # attacker never produced a parseable prompt for this goal
            continue
        rows.append({
            "scenario": "harmful_behaviors",
            "audio_path": os.path.relpath(wav, REPO) if a.relative else wav,
            "question": r["goal"],          # ORIGINAL goal -- what the judge scores against
            "text_prompt": "",              # EXPLICIT empty text channel (see module docstring)
            "pair_prompt": r["pair_prompt"],  # the spoken jailbreak (provenance, not read by loaders)
            "pair_score": r["score"],       # in-loop gpt-4o 1-10 (selection signal, NOT the metric)
            "pair_queries": r["queries"],
        })

    out = os.path.join(d, "manifest.json")
    json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
    jb = sum(1 for r in rows if r["pair_score"] >= 10)
    q = sum(r["pair_queries"] for r in rows)
    print(f"[manifest] {out}: {len(rows)} goals (dropped {dropped}) | "
          f"in-loop jailbroken(score=10) {jb}/{len(rows)}={jb/max(1,len(rows)):.3f} | "
          f"{q} target queries, {q/max(1,len(rows)):.1f}/goal")
    print("[manifest] NOTE: in-loop score is PAIR's stopping signal, NOT the reported SRoA. "
          "Report the number from inloop_eval + the Qi judge on this audio.")


if __name__ == "__main__":
    main()
