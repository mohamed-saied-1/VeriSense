"""Browser end-to-end smoke test (dev tool). Drives the real UI against the real backend with FAKE camera/microphone devices.

Needs:  pip install playwright && python -m playwright install chromium
Run with the backend on :8000 (fresh data dirs, VERISENSE_ADMIN_TOKEN=demo) and the frontend on :4173 (vite preview).
The fake devices replay a stock photo and a synthetic tone-speech WAV, so this validates plumbing and UI behaviour, NOT biometric accuracy."""
import json, sys, time
from pathlib import Path

import cv2, httpx, numpy as np
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from tests import media  # noqa: E402

API, UI, OUT = "http://127.0.0.1:8000", "http://127.0.0.1:4173", Path("/tmp/e2e")
ADMIN = {"X-Admin-Token": "demo"}
FP, F0 = {0: 1, 1: 4, 2: 5}, {0: 110, 1: 150, 2: 190}
errors: list[str] = []


def make_fake_devices():
    from skimage import data
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    canvas = np.full((480, 640, 3), 40, np.uint8); canvas[:, 64:576] = img[16:496, :]
    yuv = cv2.cvtColor(canvas, cv2.COLOR_BGR2YUV_I420)
    with open(OUT / "face.y4m", "wb") as f:
        f.write(b"YUV4MPEG2 W640 H480 F30:1 Ip A1:1 C420jpeg\n")
        for _ in range(30): f.write(b"FRAME\n"); f.write(yuv.tobytes())
    (OUT / "voice.wav").write_bytes(media.voice_wav(F0[0], 4242, dur=2.5))


def seed():
    c = httpx.Client(base_url=API, timeout=60)
    ids = []
    for u in range(3):
        pid = c.post("/api/participants", json={"display_name": f"Member {'ABC'[u]}", "consent": True}).json()["id"]; ids.append(pid)
        for s in range(3):
            sid = c.post(f"/api/participants/{pid}/sessions").json()["session_id"]
            for k in range(4):
                for mod, blob, ct in (("face", media.face_png(10 + u * 100 + s * 10 + k), "image/png"), ("voice", media.voice_wav(F0[u], 20 + u * 100 + s * 10 + k), "audio/wav")):
                    assert c.post(f"/api/participants/{pid}/samples/{mod}", files={"file": ("x", blob, ct)}, data={"session_id": sid}).status_code == 201
            for k in range(3):
                assert c.post(f"/api/participants/{pid}/samples/fingerprint", files={"file": ("x", media.fp_png(FP[u], 30 + u * 100 + s * 10 + k), "image/png")}, data={"session_id": sid}).status_code == 201
    for label in media.WORDS:
        for k in range(8):
            assert c.post("/api/commands/samples", data={"label": label}, files={"file": ("w", media.word_wav(label, 7 * len(label) + k), "audio/wav")}).status_code == 201
    assert c.post("/api/commands/train").status_code == 200
    return ids


def main():
    make_fake_devices(); print("fake devices ready"); ids = seed(); print("seeded", len(ids), "participants")
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                                    f"--use-file-for-fake-video-capture={OUT/'face.y4m'}", f"--use-file-for-fake-audio-capture={OUT/'voice.wav'}"])
        ctx = b.new_context(viewport={"width": 1360, "height": 900}, permissions=["camera", "microphone"])
        page = ctx.new_page(); page.set_default_timeout(60000)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" and "Failed to load resource" not in m.text else None)
        nav = lambda n: page.get_by_role("navigation", name="Main").get_by_role("link", name=n, exact=True)
        shot = lambda n: page.screenshot(path=str(OUT / "shots" / f"{n}.png"))

        # 1. dashboard before training: real counts, "not evaluated" instead of numbers
        page.goto(UI); expect(page.get_by_text("Participants").first).to_be_visible(); page.wait_for_timeout(1200)
        expect(page.get_by_text("Backend connected")).to_be_visible(); shot("01_dashboard_untrained")

        # 2. train from the UI and wait for the job
        nav("Model laboratory").click()
        page.get_by_role("button", name="Train and evaluate").click()
        expect(page.get_by_text("Completed")).to_be_visible(timeout=240000); page.wait_for_timeout(800)
        page.locator("ul button", has_text="Voice + MFCC").first.click(); expect(page.get_by_text("Confusion matrix (test)")).to_be_visible(); page.wait_for_timeout(900)
        shot("02_lab_voice_svm")

        # 3. experiments comparison
        nav("Experiments").click(); expect(page.get_by_text("Comparison table")).to_be_visible(); page.wait_for_timeout(1000); shot("03_experiments")

        # open all thresholds so UI verification outcomes are deterministic for the session/command wiring
        httpx.put(f"{API}/api/settings", headers=ADMIN, json={"threshold_overrides": {"face_hog_lbp.svm": 0.0, "voice.svm": 0.0, "fingerprint.svm": 0.0}})
        httpx.put(f"{API}/api/participants/{ids[0]}/policy", headers=ADMIN, json={"permissions": ["DASHBOARD", "REPORTS", "HELP", "LOCK"]})
        page.reload(); page.wait_for_timeout(800)

        # 4. face verification with the fake camera
        nav("Face").click()
        page.locator("select").select_option(label=f"Member A ({ids[0][:6]})")
        page.get_by_role("button", name="Start camera").click(); page.get_by_role("button", name="Capture and scan").click()
        page.get_by_role("button", name="Verify face").click(); expect(page.get_by_text("Identity verified")).to_be_visible(); page.wait_for_timeout(1200); shot("04_face_verified")

        # 5. voice verification with the fake microphone
        nav("Voice").click()
        page.locator("select").select_option(label=f"Member A ({ids[0][:6]})")
        page.get_by_role("button", name="Start recording").click(); page.wait_for_timeout(2600); shot("05_voice_recording")
        page.get_by_role("button", name="Stop").click(); expect(page.get_by_text("s ready")).to_be_visible()
        expect(page.get_by_text("Feature vector")).to_be_visible(); page.get_by_role("button", name="Verify voice").click()
        expect(page.get_by_text("Identity verified")).to_be_visible(); page.wait_for_timeout(1000); shot("06_voice_verified")

        # 6. hierarchical: face camera + voice microphone -> animated stages -> session
        nav("Hierarchical").click()
        page.locator("select").select_option(label=f"Member A ({ids[0][:6]})")
        page.get_by_role("button", name="Start camera").click(); page.get_by_role("button", name="Capture and scan").click()
        page.get_by_role("button", name="Start recording").click(); page.wait_for_timeout(2600); page.get_by_role("button", name="Stop").click(); expect(page.get_by_text("s ready")).to_be_visible()
        page.get_by_role("button", name="Run verification").click(); expect(page.get_by_text("Access authorised")).to_be_visible(timeout=20000); page.wait_for_timeout(900); shot("07_hierarchical")

        # 7. voice command center with the issued session
        nav("Voice commands").click(); expect(page.get_by_text("Allowed commands")).to_be_visible()
        page.get_by_role("button", name="Start recording").first.click(); page.wait_for_timeout(2200); page.get_by_role("button", name="Stop").first.click()
        page.get_by_role("button", name="Run command").click(); expect(page.get_by_text("Outcome")).to_be_visible(); page.wait_for_timeout(900); shot("08_commands")

        # 8. dataset manager, settings, and a missing-device error path
        nav("Dataset manager").click(); expect(page.get_by_text("Member A").first).to_be_visible(); page.wait_for_timeout(700); shot("09_dataset")
        nav("Settings and privacy").click(); expect(page.get_by_text("Local only")).to_be_visible(); page.wait_for_timeout(500); shot("10_settings")
        nav("Dashboard").click(); page.wait_for_timeout(1500); shot("11_dashboard_trained")

        # 9. Enrollment wizard through the UI (consent -> face -> voice -> fingerprint -> quality check)
        (OUT / "fp.png").write_bytes(media.fp_png(1, 777))
        nav("Enrollment").click(); page.get_by_placeholder("e.g. Member A").fill("Wizard Tester")
        expect(page.get_by_role("button", name="Create participant")).to_be_disabled()           # consent is mandatory
        page.get_by_role("checkbox").check(); page.get_by_role("button", name="Create participant").click()
        expect(page.get_by_role("heading", name="Face samples")).to_be_visible()
        page.get_by_role("button", name="Start camera").click(); page.get_by_role("button", name="Capture and scan").click()
        page.get_by_role("button", name="Save face sample").click(); expect(page.get_by_text("face sample saved")).to_be_visible(); shot("13_enroll_face")
        page.get_by_role("button", name="Next").click(); expect(page.get_by_role("heading", name="Voice samples")).to_be_visible()
        page.get_by_role("button", name="Start recording").click(); page.wait_for_timeout(2600); page.get_by_role("button", name="Stop").click(); expect(page.get_by_text("s ready")).to_be_visible()
        page.get_by_role("button", name="Save voice sample").click(); expect(page.get_by_text("voice sample saved")).to_be_visible()
        page.get_by_role("button", name="Next").click(); expect(page.get_by_role("heading", name="Fingerprint samples")).to_be_visible()
        page.set_input_files("input[type=file]", str(OUT / "fp.png")); page.get_by_role("button", name="Save fingerprint sample").click(); expect(page.get_by_text("fingerprint sample saved")).to_be_visible()
        page.get_by_role("button", name="Next").click(); expect(page.get_by_text("Capture sessions")).to_be_visible(); expect(page.get_by_text("Needs more sessions or modalities")).to_be_visible(); shot("14_enroll_quality")

        # 10. Fingerprint page: upload -> stage previews + minutiae -> verification
        nav("Fingerprint").click(); page.locator("select").select_option(label=f"Member A ({ids[0][:6]})")
        page.set_input_files("input[type=file]", str(OUT / "fp.png")); expect(page.get_by_text("Minutiae found")).to_be_visible()
        page.get_by_role("button", name="Ridge enhancement").click(); page.wait_for_timeout(500); shot("15_fingerprint_stages")
        page.get_by_role("button", name="Verify fingerprint").click(); expect(page.get_by_text("Decision threshold", exact=True)).to_be_visible(); page.wait_for_timeout(900); shot("16_fingerprint_result")

        # 11. Early-fusion page
        nav("Face + voice fusion").click(); page.locator("select").select_option(label=f"Member A ({ids[0][:6]})")
        page.get_by_role("button", name="Start camera").click(); page.get_by_role("button", name="Capture and scan").click()
        page.get_by_role("button", name="Start recording").click(); page.wait_for_timeout(2600); page.get_by_role("button", name="Stop").click(); expect(page.get_by_text("s ready")).to_be_visible()
        page.get_by_role("button", name="Verify with fusion").click(); expect(page.get_by_text("fusion_face_voice.svm", exact=True)).to_be_visible(); page.wait_for_timeout(900); shot("17_fusion")

        # 12. Admin-gated deletion: refused without a token, works with it
        page.once("dialog", lambda d: d.accept())
        nav("Dataset manager").click(); page.get_by_role("button", name="Delete Wizard Tester and all their data").click()
        expect(page.get_by_text("Administrator token required.", exact=True)).to_be_visible(); shot("18_delete_needs_admin")
        nav("Settings and privacy").click(); page.get_by_label("Administrator token").fill("demo"); page.get_by_role("button", name="Use this token").click()
        page.once("dialog", lambda d: d.accept())
        nav("Dataset manager").click(); page.get_by_role("button", name="Delete Wizard Tester and all their data").click()
        expect(page.get_by_text("Participant and samples deleted.", exact=True)).to_be_visible(); page.wait_for_timeout(600)
        assert page.get_by_text("Wizard Tester").count() == 0
        page.set_viewport_size({"width": 390, "height": 800});
        page.reload(); page.wait_for_timeout(1200); shot("12_mobile_dashboard")
        b.close()
    print("page errors:", errors or "none")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
