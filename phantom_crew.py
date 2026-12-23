import os, sys, queue, threading, subprocess, urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import cv2, numpy as np, customtkinter as ctk, imageio_ffmpeg
from PIL import Image, ImageOps

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {"face_detection_yunet_2023mar.onnx": "face_detection_yunet/",
          "face_recognition_sface_2021dec.onnx": "face_recognition_sface/"}
HOME = Path.home() / ".phantomcrew"
BG, PANEL, SILVER, DIM = "#08080A", "#141417", "#E6E8EC", "#8A8E97"
LINE, FONT = "#26272C", "Segoe UI"
NOWINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

def asset(name):
    return str(Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / name)

def model(name):
    HOME.mkdir(exist_ok=True)
    path = HOME / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(ZOO + MODELS[name] + name, tmp)
        tmp.rename(path)
    return str(path)

class Engine:
    def __init__(self):
        d, r = MODELS
        self.det = cv2.FaceDetectorYN.create(model(d), "", (320, 320), 0.8)
        self.rec = cv2.FaceRecognizerSF.create(model(r), "")

    def faces(self, img):
        if img.shape[1] > 960:
            img = cv2.resize(img, None, fx=960 / img.shape[1], fy=960 / img.shape[1])
        self.det.setInputSize((img.shape[1], img.shape[0]))
        found = self.det.detect(img)[1]
        return img, ([] if found is None else found)

    def feature(self, img, face):
        return self.rec.feature(self.rec.alignCrop(img, face)).copy()

    def reference(self, path):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Can't open that photo. Use a JPG or PNG.")
        img, found = self.faces(img)
        if not len(found):
            raise ValueError("No face found in the photo. Use a clear front-facing one.")
        return self.feature(img, max(found, key=lambda f: f[2] * f[3]))

    def scan(self, video, ref, strict, progress, stop):
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
        step = max(1, round(fps / 5))          # check 5 frames per second
        hits, i = [], 0
        while not stop.is_set() and cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    img, found = self.faces(frame)
                    if any(ref is None or self.rec.match(ref, self.feature(img, f),
                           cv2.FaceRecognizerSF_FR_COSINE) >= strict for f in found):
                        hits.append(i / fps)
                progress(min(i / total, 1), merge(hits, step / fps), total / fps)
            i += 1
        cap.release()
        return merge(hits, step / fps)

def merge(hits, sample, gap=0.7, shortest=0.8):
    out = []
    for t in hits:
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t + sample
        else:
            out.append([t, t + sample])
    return [(a, b) for a, b in out if b - a >= shortest]

def cut(video, start, end, dest, audio):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", video, "-t", f"{end - start:.3f}",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast"]
    cmd += ["-c:a", "aac", "-b:a", "192k"] if audio else ["-an"]
    subprocess.run(cmd + [str(dest)], check=True, creationflags=NOWINDOW)

class App(ctk.CTk):
    def __init__(self):
        ctk.set_appearance_mode("dark")
        super().__init__(fg_color=BG)
        self.title("Phantom Crew Scene Pack Generator")
        self.geometry("980x660"); self.minsize(980, 660)
        self.videos, self.photo, self.out = [], None, str(Path.home() / "PhantomCrew Packs")
        self.q, self.stop, self.worker = queue.Queue(), threading.Event(), None
        self.scenes, self.length = [], 1
        if sys.platform == "win32":   # after CustomTkinter sets its own icon
            self.after(250, lambda: self.iconbitmap(asset("logo.ico")))

        side = ctk.CTkFrame(self, width=300, fg_color="black", corner_radius=0)
        side.pack(side="left", fill="y"); side.pack_propagate(False)
        logo = ctk.CTkImage(Image.open(asset("logo.png")), size=(240, 240))
        ctk.CTkLabel(side, image=logo, text="").pack(pady=(90, 28))
        self.text(side, "Scene Pack Generator", 22, SILVER).pack()
        self.text(side, "Every scene with your face pick,\ncut into clips.", 13).pack(pady=8)
        ctk.CTkFrame(self, width=1, fg_color=LINE, corner_radius=0).pack(side="left", fill="y")

        main = ctk.CTkFrame(self, fg_color=BG)
        main.pack(side="left", fill="both", expand=True, padx=36, pady=28)

        v = self.card(main)
        self.v_lbl = self.text(v, "No videos yet", 13)
        self.head(v, "Videos", self.v_lbl, "Add videos", self.pick_videos)

        p = self.card(main)
        self.thumb = ctk.CTkLabel(p, text="?", width=52, height=52, fg_color=LINE,
                                  corner_radius=8, text_color=DIM)
        self.thumb.pack(side="left", padx=(14, 0), pady=12)
        self.p_lbl = self.text(p, "No photo, so every face is kept", 13)
        self.head(p, "Face", self.p_lbl, "Choose photo", self.pick_photo)

        o = self.card(main)
        self.o_lbl = self.text(o, self.short(self.out), 13)
        self.head(o, "Save to", self.o_lbl, "Change folder", self.pick_out)

        opts = ctk.CTkFrame(main, fg_color="transparent"); opts.pack(fill="x", pady=(14, 0))
        self.s_lbl = self.text(opts, "Match strictness: 0.36", 13, SILVER)
        self.s_lbl.pack(side="left")
        self.audio = ctk.CTkSwitch(opts, text="Keep audio", progress_color=DIM)
        self.audio.select(); self.audio.pack(side="right")
        self.strict = ctk.CTkSlider(main, from_=0.25, to=0.55, button_color=SILVER,
            button_hover_color="white", progress_color=DIM, fg_color=LINE,
            command=lambda x: self.s_lbl.configure(text=f"Match strictness: {x:.2f}"))
        self.strict.set(0.36); self.strict.pack(fill="x", pady=8)
        self.text(main, "Lower finds more scenes. Higher avoids wrong faces.", 12).pack(anchor="w")

        # Timeline: silver blocks mark where scenes were found
        self.line = tk.Canvas(main, height=46, bg=PANEL, highlightthickness=0)
        self.line.pack(fill="x", pady=(20, 8))
        self.line.bind("<Configure>", lambda e: self.draw())
        self.bar = ctk.CTkProgressBar(main, height=4, progress_color=SILVER, fg_color=LINE)
        self.bar.set(0); self.bar.pack(fill="x")
        self.status = self.text(main, "Add a video to start.", 13)
        self.status.configure(wraplength=560, justify="left")
        self.status.pack(anchor="w", pady=8)

        foot = ctk.CTkFrame(main, fg_color="transparent"); foot.pack(side="bottom", fill="x")
        self.button(foot, "Open folder", self.open_out, 130, 52).pack(side="right", padx=(10, 0))
        self.go = ctk.CTkButton(foot, text="Make scene pack", height=52, fg_color=SILVER,
            hover_color="white", text_color="black", font=(FONT, 18, "bold"), command=self.toggle)
        self.go.pack(side="left", fill="x", expand=True)
        self.after(100, self.poll)

    def text(self, parent, value, size, color=DIM):
        return ctk.CTkLabel(parent, text=value, text_color=color, font=(FONT, size))

    def button(self, parent, label, command, width=130, height=34):
        return ctk.CTkButton(parent, text=label, command=command, width=width, height=height,
            fg_color="transparent", border_width=1, border_color="#4A4D55",
            hover_color=LINE, text_color=SILVER, font=(FONT, 13))

    def card(self, parent):
        box = ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=10)
        box.pack(fill="x", pady=4)
        return box

    def head(self, box, title, info, label, command):
        self.button(box, label, command).pack(side="right", padx=14)
        col = ctk.CTkFrame(box, fg_color="transparent")
        col.pack(side="left", fill="x", expand=True, padx=14, pady=10)
        self.text(col, title, 15, SILVER).pack(anchor="w")
        info.pack(in_=col, anchor="w"); info.lift()

    def short(self, s, n=55):
        return s if len(s) <= n else "..." + s[-n:]

    def draw(self):
        c = self.line; c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if not self.scenes:
            c.create_text(w / 2, h / 2, text="Found scenes appear here", fill=DIM, font=(FONT, 10))
        for a, b in self.scenes:
            x = a / self.length * w
            c.create_rectangle(x, 8, max(x + 2, b / self.length * w), h - 8, fill=SILVER, width=0)

    def pick_videos(self):
        f = filedialog.askopenfilenames(filetypes=[("Videos", "*.mp4 *.mkv *.mov *.avi *.webm")])
        if f:
            self.videos = list(f)
            more = f" and {len(f) - 1} more" if len(f) > 1 else ""
            self.v_lbl.configure(text=self.short(Path(f[0]).name, 40) + more)

    def pick_photo(self):
        f = filedialog.askopenfilename(filetypes=[("Photos", "*.jpg *.jpeg *.png")])
        image, info = None, "No photo, so every face is kept"
        if f:
            try:
                image = ctk.CTkImage(ImageOps.fit(ImageOps.exif_transpose(Image.open(f)), (104, 104)), size=(52, 52))
                info = self.short(Path(f).name, 40)
            except OSError:
                f, info = "", "Can't open that photo. Use a JPG or PNG."
        self.photo = f or None
        self.thumb.destroy()
        self.thumb = ctk.CTkLabel(self.p_lbl.master, image=image, text="" if image else "?",
                                  width=52, height=52, fg_color=LINE, text_color=DIM)
        col = self.p_lbl.pack_info()["in"]
        self.thumb.pack(side="left", padx=(14, 0), before=col)
        self.p_lbl.configure(text=info)

    def pick_out(self):
        d = filedialog.askdirectory()
        if d:
            self.out = d
            self.o_lbl.configure(text=self.short(d))

    def open_out(self):
        Path(self.out).mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(self.out)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", self.out])

    def toggle(self):
        if self.worker and self.worker.is_alive():
            self.stop.set(); return
        if not self.videos:
            self.status.configure(text="Add at least one video first."); return
        self.stop.clear(); self.go.configure(text="Stop")
        args = (self.videos, self.photo, self.out, self.strict.get(), bool(self.audio.get()))
        self.worker = threading.Thread(target=self.run, args=args, daemon=True)
        self.worker.start()

    def run(self, videos, photo, out, strict, audio):
        say, bar = lambda s: self.q.put(("s", s)), lambda v, *t: self.q.put(("p", (v, t)))
        try:
            say("Getting ready. The first run downloads the face models (about 40 MB).")
            eng = Engine()
            ref = eng.reference(photo) if photo else None
            count = 0
            for n, video in enumerate(videos, 1):
                name = Path(video).stem
                say(f"Finding faces in video {n} of {len(videos)}: {name[:40]}")
                scenes = eng.scan(video, ref, strict, bar, self.stop)
                if self.stop.is_set():
                    break
                folder, k = Path(out) / name, 2
                while folder.exists():   # never overwrite an earlier pack
                    folder, k = Path(out) / f"{name} ({k})", k + 1
                folder.mkdir(parents=True, exist_ok=True)
                for i, (a, b) in enumerate(scenes, 1):
                    if self.stop.is_set():
                        break
                    say(f"Cutting scene {i} of {len(scenes)}")
                    cut(video, a, b, folder / f"PhantomCrew_{i:03d}.mp4", audio)
                    bar(i / len(scenes)); count += 1
            done = "Stopped." if self.stop.is_set() else "Done."
            say(f"{done} {count} scenes saved to {out}" if count else
                f"{done} No scenes saved. Try lower strictness or another photo.")
        except Exception as e:
            say(f"Couldn't finish: {e}")
        self.q.put(("end", None))

    def poll(self):
        while not self.q.empty():
            kind, v = self.q.get()
            if kind == "s": self.status.configure(text=v)
            elif kind == "p":
                self.bar.set(v[0])
                if v[1]:
                    self.scenes, self.length = v[1]
                    self.draw()
            else: self.go.configure(text="Make scene pack")
        self.after(100, self.poll)

if __name__ == "__main__":
    App().mainloop()
