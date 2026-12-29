"""Render the teammate's card UI (their renderer, unchanged: card, progress ring, checklist, timeline, 3D "Recognised state"
inset) to mp4 for the 32 test recordings, showing the reported system "v14 + TCN": the app data made by build_v14_tcn.py
(engine_pred_v14.json = v14's steps and its own mistake alerts, TCN actions; asd_v14.jsonl = v14's state for the 3D inset).
The ensemble's final-label chip is left out: it is not part of v14 + TCN.
Run from the teammate's checkout (needs the CAD part_geometries, the videos and the fonts bahnschrift.ttf,
segoeui.ttf and seguisb.ttf: present on Windows, elsewhere give their folder with --fonts):
    python render_cards.py <out_dir> [rid ...] [--outputs <app_dir from build_v14_tcn.py>] [--clip SECONDS]
        [--early-warnings] [--fonts DIR]
An alert raised as the recording ends is held on the card for 6 s before the end card (else it would never be seen).
--early-warnings also shows the assistant engine's yellow "Wait" warnings (engine_pred_asdv14.json). They are an extra rule
layer: not STARE's own alerts and not part of its reported mistake results. On Windows (the voice is a Windows one) these
videos also get the alert tones and speech of assist/tools/add_sound.py."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import assist.tools.overlay_cards as OC
from assist.common import load_config
from assist.industreal import SPLITS

RUN = "pred_v14"
from assist.run_engine import ASD_FILES
ASD_FILES["v14"] = "asd_v14.jsonl"          # v14's own state (3D inset)
args = sys.argv[1:]
opts = {}
early = "--early-warnings" in args
args = [a for a in args if a != "--early-warnings"]
for key in ("--clip", "--outputs", "--fonts"):
    if key in args:
        k = args.index(key); opts[key] = args[k + 1]; del args[k:k + 2]
out = Path(args[0]).resolve(); rids = args[1:] or SPLITS["test"]
if "--fonts" in opts:
    import assist.tools.render_overlay as RO
    RO.FONTS = Path(opts["--fonts"]).resolve()
OC.ROOT = Path(out.anchor)                   # their end-of-video print shows the path relative to ROOT
cfg = load_config()
if "--outputs" in opts:                       # the app data, with the hand tracks build_v14_tcn.py put there
    cfg["paths"]["out"] = Path(opts["--outputs"]).resolve()
clip = float(opts["--clip"]) if "--clip" in opts else None


def end_alert(alerts: list, duration: float) -> dict | None:
    """What fired as the recording ended: the first alert, naming every step with that same type and time."""
    late = [a for a in alerts if a["kind"] == "mistake" and a["t"] >= duration]
    if not late:
        return None
    same = [a for a in late if (a["type"], a["t"]) == (late[0]["type"], late[0]["t"])]
    names = [a["title"].split(": ", 1)[-1] for a in same]
    text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return {**late[0], "title": f"{late[0]['title'].split(': ', 1)[0]}: {text}"}


def with_warnings(rid: str) -> str:
    """STARE's result plus the engine's early warnings, as its own run file."""
    d = cfg["paths"]["out"] / rid
    res, eng = (json.loads((d / f"engine_{r}.json").read_text(encoding="utf-8")) for r in (RUN, "pred_asdv14"))
    res["alerts"] = sorted(res["alerts"] + [a for a in eng["alerts"] if a["type"] == "early_warning"], key=lambda a: a["t"])
    (d / f"engine_{RUN}_warnings.json").write_text(json.dumps(res), encoding="utf-8")
    return f"{RUN}_warnings"


def add_sound(video: Path, res: dict) -> None:
    """The assistant's alert tones and speech, for the alerts shown on the cards; the picture is not changed."""
    import imageio_ffmpeg
    from assist.dashboard.data import spoken_text
    from assist.tools.add_sound import build_track, write_video
    names = {s["id"]: s["name"][0].lower() + s["name"][1:] for s in res["steps"]}
    alerts = [dict(a) for a in res["alerts"] if a["t"] <= res["duration_s"]]
    for a in alerts:
        if a["type"] == "wrong_order":
            a["why"] = f"was done before {' and '.join(names[m] for m in a['missing'])}."
        a["spoken"] = spoken_text(a)
    if not any(a["spoken"] for a in alerts):
        return
    voice, made = video.parent / "_sound", video.with_name(f"{video.stem}_sound.mp4")
    track, _, _ = build_track(alerts, imageio_ffmpeg.count_frames_and_secs(str(video))[1], "David", voice)
    write_video(video, track, made, voice)
    made.replace(video)


for rid in rids:
    dest = out / f"{rid}.mp4"
    if dest.exists() and clip is None:
        continue
    t0 = time.time()
    run = with_warnings(rid) if early else RUN
    res = json.loads((cfg["paths"]["out"] / rid / f"engine_{run}.json").read_text(encoding="utf-8"))
    OC.render(rid, run, cfg, dest, cad=True, action_end=False, stop=clip,
              final_alert=end_alert(res["alerts"], res["duration_s"]))
    if early and clip is None and sys.platform == "win32":
        add_sound(dest, res)
    print(json.dumps({"rid": rid, "seconds": round(time.time() - t0, 1)}), flush=True)
