"""Dark-only CustomTkinter GUI for direct multimedia compression outputs.

The GUI uses ``CompressionManager`` to compress and save outputs directly.
Long-running codec and pure-Python work runs in a background thread.
"""
from __future__ import annotations

import io
import os
import queue
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from compression.compressor import CompressionManager
from gui.media_preview import (
    create_audio_waveform,
    extract_video_frame,
    find_ffplay,
    get_media_summary,
)

try:  # optional: drag & drop support
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _HAS_DND = True
except Exception:  # pragma: no cover
    _HAS_DND = False

if _HAS_DND:
    class _Base(ctk.CTk, TkinterDnD.DnDWrapper):
        pass
else:  # pragma: no cover
    class _Base(ctk.CTk):
        pass


# --------------------------------------------------------------------------- theme
BG = "#050505"
CARD = "#0A0A0A"
CARD_ALT = "#121212"
BORDER = "#262626"
TEXT = "#FFFFFF"
MUTED = "#A3A3A3"
ACCENT = "#262626"
ACCENT_HOVER = "#262626"
GOOD = "#22C55E"
WARN = "#F59E0B"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FILETYPES = [
    ("Supported media", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.wav *.mp3 *.flac *.ogg "
                        "*.m4a *.aac *.opus *.mp4 *.avi *.mkv *.mov *.m4v *.webm"),
    ("All files", "*.*"),
]

ALGORITHMS = {  # media kind -> [(label, key, Lossy/Lossless)]
    "image": [
        ("Huffman", "huffman", "Lossless"),
        ("Shannon-Fano", "shannon-fano", "Lossless"),
        ("RLE", "rle", "Lossless"),
    ],
    "audio": [("Opus", "opus", "Lossy")],
    "video": [("H.264", "h264", "Lossy")],
    "other": [
        ("Huffman", "huffman", "Lossless"),
        ("RLE", "rle", "Lossless"),
    ],
}
FRIENDLY = {
    "huffman": "Huffman", "rle": "RLE", "shannon-fano": "Shannon-Fano",
    "opus": "Opus", "h264": "H.264",
}


def fmt_size(n: float) -> str:
    if n < 1024:
        return f"{int(n)} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.2f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.2f} MB"
    return f"{n / 1024 ** 3:.2f} GB"


def make_thumb(source, box=(300, 200)) -> ctk.CTkImage | None:
    """Create a CTkImage thumbnail from an image, path, or bytes."""
    try:
        if isinstance(source, Image.Image):
            img = source.copy()
        else:
            img = Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source)
        img.load()
        img = img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
        img.thumbnail(box, Image.LANCZOS)
        return ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
    except Exception:
        return None


# --------------------------------------------------------------------------- app
class CompressionApp(_Base):
    def __init__(self):
        super().__init__()
        self.title("Multimedia Compression Analyzer")
        self.geometry("1100x760")
        self.minsize(940, 660)
        self.configure(fg_color=BG)

        self.manager = CompressionManager()
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.preview_tmp = tempfile.TemporaryDirectory(prefix="multimedia_preview_")
        self._media_process: subprocess.Popen | None = None
        self._preview_refs = []
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # compress state
        self.file_path: Path | None = None
        self.kind = "other"
        self.result = None
        self._build_layout()
        self._build_compress_page()
        self._enable_drop()
        self.show_page("compress")
        self.after(80, self._poll_events)

    # ------------------------------------------------------------------ layout
    def _build_layout(self):
        # Single full-width workspace: no navigation sidebar.
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=0, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=1)
        self.pages_host = main

    # ------------------------------------------------------------------ helpers
    def _card(self, parent, **kw):
        return ctk.CTkFrame(parent, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER, **kw)

    def _heading(self, parent, title, subtitle=""):
        ctk.CTkLabel(parent, text=title, font=ctk.CTkFont(size=26, weight="bold"),
                     text_color=TEXT, anchor="w").pack(anchor="w")
        if subtitle:
            ctk.CTkLabel(parent, text=subtitle, font=ctk.CTkFont(size=13), text_color=MUTED,
                         anchor="w").pack(anchor="w", pady=(2, 16))

    def _primary_btn(self, parent, text, command, **kw):
        return ctk.CTkButton(parent, text=text, command=command, height=44, corner_radius=12,
                             font=ctk.CTkFont(size=14, weight="bold"), fg_color=ACCENT,
                             hover_color=ACCENT_HOVER, text_color="white",
                             text_color_disabled=("#c9cbe8", "#6f7390"), **kw)

    def _secondary_btn(self, parent, text, command, **kw):
        return ctk.CTkButton(parent, text=text, command=command, height=44, corner_radius=12,
                             font=ctk.CTkFont(size=14, weight="bold"), fg_color=CARD_ALT,
                             hover_color=BORDER, text_color=TEXT, **kw)

    def _stat_tile(self, parent, caption):
        tile = ctk.CTkFrame(parent, fg_color=CARD_ALT, corner_radius=12)
        value = ctk.CTkLabel(tile, text="—", font=ctk.CTkFont(size=22, weight="bold"), text_color=TEXT)
        value.pack(padx=18, pady=(14, 0), anchor="w")
        cap = ctk.CTkLabel(tile, text=caption, font=ctk.CTkFont(size=12), text_color=MUTED)
        cap.pack(padx=18, pady=(0, 14), anchor="w")
        value.caption = cap
        return tile, value

    def show_page(self, key):
        for k, page in self.pages.items():  # tkraise() does not work on scrollable frames
            if k == key:
                page.grid()
            else:
                page.grid_remove()

    def set_status(self, text, level="info"):
        # No persistent status strip: only show messages that need attention.
        if level == "error":
            messagebox.showerror("Multimedia Compression Analyzer", text, parent=self)
        elif level == "warn":
            messagebox.showwarning("Multimedia Compression Analyzer", text, parent=self)
        elif level == "success":
            messagebox.showinfo("Multimedia Compression Analyzer", text, parent=self)

    def set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        for b in (self.compress_btn, self.pick_btn):
            b.configure(state=state)
        if busy:
            self.c_progress.grid()
            self.c_progress.start()
        else:
            self.c_progress.stop()
            self.c_progress.grid_remove()

    # ------------------------------------------------------------------ drag & drop
    def _enable_drop(self):
        self.dnd_active = False
        if not _HAS_DND:
            return
        try:
            self.TkdndVersion = TkinterDnD._require(self)
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._on_drop)
            self.dnd_active = True
        except Exception:
            self.dnd_active = False

    def _on_drop(self, event):
        files = self.tk.splitlist(event.data)
        if not files or self.busy:
            return
        path = Path(files[0])
        self.show_page("compress")
        self.load_file(path)

    # ------------------------------------------------------------------ compress page
    def _build_compress_page(self):
        self.pages = {}
        page = ctk.CTkScrollableFrame(self.pages_host, fg_color="transparent", corner_radius=0)
        page.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=(6, 0))
        page.grid_columnconfigure(0, weight=1)
        self.pages["compress"] = page
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 18))
        body.grid_columnconfigure(0, weight=1)
        head = ctk.CTkFrame(body, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew")
    

        # --- file card
        fc = self._card(body)
        fc.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        fc.grid_columnconfigure(1, weight=1)
        self.src_thumb = ctk.CTkLabel(fc, text="FILE", width=136, height=112, corner_radius=14,
                                      fg_color=CARD_ALT, text_color=MUTED,
                                      font=ctk.CTkFont(size=13, weight="bold"))
        self.src_thumb.grid(row=0, column=0, rowspan=2, padx=20, pady=20)
        info = ctk.CTkFrame(fc, fg_color="transparent")
        info.grid(row=0, column=1, sticky="sw", pady=(20, 0))
        self.src_name = ctk.CTkLabel(info, text="No file selected", text_color=TEXT, anchor="w",
                                     font=ctk.CTkFont(size=17, weight="bold"))
        self.src_name.pack(anchor="w")
        self.src_meta = ctk.CTkLabel(info, text="", text_color=MUTED, anchor="w",
                                     font=ctk.CTkFont(size=13))
        self.src_meta.pack(anchor="w", pady=(6, 0))
        self.src_details = ctk.CTkLabel(info, text="", text_color=MUTED, anchor="w",
                                       font=ctk.CTkFont(size=12), justify="left")
        self.src_details.pack(anchor="w", pady=(6, 0))
        self.pick_btn = self._primary_btn(fc, "Browse files", self.choose_file, width=140)
        self.pick_btn.grid(row=0, column=2, rowspan=2, padx=22)

        # --- settings card
        sc = self._card(body)
        sc.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        sc.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(sc, text="Algorithm", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")
                     ).grid(row=0, column=0, sticky="w", padx=22, pady=(18, 8))
        self.algo_seg = ctk.CTkSegmentedButton(sc, values=["Huffman", "RLE"], command=self._algo_changed,
                                               selected_color=ACCENT, selected_hover_color=ACCENT_HOVER,
                                               unselected_color=CARD_ALT, unselected_hover_color=BORDER,
                                               text_color=TEXT, height=36)
        self.algo_seg.grid(row=1, column=0, sticky="ew", padx=22)
        self.algo_desc = ctk.CTkLabel(sc, text="Lossless", text_color=GOOD,
                                      font=ctk.CTkFont(size=12, weight="bold"), anchor="w")
        self.algo_desc.grid(row=2, column=0, sticky="w", padx=22, pady=(10, 0))

        qrow = ctk.CTkFrame(sc, fg_color="transparent")
        self.quality_row = qrow
        qrow.grid(row=3, column=0, sticky="ew", padx=22, pady=(10, 20))
        qrow.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(qrow, text="Quality", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")
                     ).grid(row=0, column=0, sticky="w")
        self.quality = ctk.IntVar(value=50)
        self.quality_slider = ctk.CTkSlider(qrow, from_=1, to=100, number_of_steps=99, variable=self.quality,
                                            command=self._quality_changed, progress_color=ACCENT,
                                            button_color=ACCENT, button_hover_color=ACCENT_HOVER)
        self.quality_slider.grid(row=0, column=1, sticky="ew", padx=18)
        self.quality_value = ctk.CTkLabel(qrow, text="50", width=40, text_color=TEXT,
                                          font=ctk.CTkFont(size=15, weight="bold"))
        self.quality_value.grid(row=0, column=2)


        # --- action row
        act = ctk.CTkFrame(body, fg_color="transparent")
        act.grid(row=3, column=0, sticky="ew", pady=(0, 14))
        act.grid_columnconfigure(0, weight=1)
        action_buttons = ctk.CTkFrame(act, fg_color="transparent")
        action_buttons.grid(row=0, column=0)
        self.compress_btn = self._primary_btn(action_buttons, "Compress", self.start_compress, width=180)
        self.compress_btn.pack(side="left")
        self.save_btn = self._secondary_btn(action_buttons, "Save Compressed File", self.save_result,
                                            width=210, state="disabled")
        self.save_btn.pack(side="left", padx=(12, 0))
        self.c_progress = ctk.CTkProgressBar(act, mode="indeterminate", progress_color=ACCENT,
                                             height=8, width=420)
        self.c_progress.grid(row=1, column=0, pady=(12, 0))
        self.c_progress.grid_remove()

        # --- result card
        self.result_card = self._card(body)
        self.result_card.grid(row=4, column=0, sticky="ew")
        self.result_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.result_card, text="Result", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")
                     ).grid(row=0, column=0, sticky="w", padx=22, pady=(18, 10))
        tiles = ctk.CTkFrame(self.result_card, fg_color="transparent")
        tiles.grid(row=1, column=0, sticky="ew", padx=22)
        for i in range(3):
            tiles.grid_columnconfigure(i, weight=1, uniform="t")
        t1, self.t_orig = self._stat_tile(tiles, "Original size")
        t2, self.t_comp = self._stat_tile(tiles, "Compressed size")
        t3, self.t_save = self._stat_tile(tiles, "Space saved")
        for i, t in enumerate((t1, t2, t3)):
            t.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0 if i == 2 else 8))
        bars = ctk.CTkFrame(self.result_card, fg_color="transparent")
        bars.grid(row=2, column=0, sticky="ew", padx=22, pady=(16, 0))
        bars.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(bars, text="Original", text_color=MUTED, width=80, anchor="w").grid(row=0, column=0)
        self.bar_orig = ctk.CTkProgressBar(bars, height=10, progress_color=MUTED)
        self.bar_orig.grid(row=0, column=1, sticky="ew", pady=4)
        ctk.CTkLabel(bars, text="Compressed", text_color=MUTED, width=80, anchor="w").grid(row=1, column=0)
        self.bar_comp = ctk.CTkProgressBar(bars, height=10, progress_color=GOOD)
        self.bar_comp.grid(row=1, column=1, sticky="ew", pady=4)
        self.result_note = ctk.CTkLabel(self.result_card, text="", text_color=MUTED, anchor="w",
                                        justify="left", wraplength=700)
        self.result_note.grid(row=3, column=0, sticky="w", padx=22, pady=(10, 0))
        self.preview_row = ctk.CTkFrame(self.result_card, fg_color="transparent")
        self.preview_row.grid(row=4, column=0, sticky="ew", padx=22, pady=(14, 20))
        self.preview_row.grid_columnconfigure((0, 1), weight=1, uniform="p")
        self.prev_orig = self._preview_box(self.preview_row, 0, "Original")
        self.prev_new = self._preview_box(self.preview_row, 1, "After compression")
        self.result_card.grid_remove()

        self._set_kind("other")

    def _preview_box(self, parent, col, caption):
        box = ctk.CTkFrame(parent, fg_color=CARD_ALT, corner_radius=12)
        box.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0 if col == 1 else 8))
        ctk.CTkLabel(box, text=caption, text_color=MUTED,
                     font=ctk.CTkFont(size=12, weight="bold")).pack(pady=(10, 4))
        details = ctk.CTkLabel(box, text="", text_color=MUTED, font=ctk.CTkFont(size=11),
                               justify="center", wraplength=390)
        details.pack(padx=10, pady=(0, 6))
        label = ctk.CTkLabel(box, text="", width=360, height=180, fg_color="transparent")
        label.pack(padx=10, pady=(0, 8), expand=True)
        controls = ctk.CTkFrame(box, fg_color="transparent")
        play = self._secondary_btn(controls, "Play", lambda: None, width=130)
        play.pack(side="left", padx=(0, 6))
        stop = self._secondary_btn(controls, "Stop", self._stop_media, width=90)
        stop.pack(side="left")
        label.details_label = details
        label.preview_controls = controls
        label.play_btn = play
        label.stop_btn = stop
        label.preview_box = box
        controls.pack_forget()
        return label

    def _set_preview(self, widget, image, details, play_path=None, media_kind=None):
        """Set a preview card with an optional Play/Stop control row."""
        preview = make_thumb(image, (360, 180)) if image is not None else None
        self._preview_refs.append(preview)
        widget.configure(image=preview, text="" if preview else "Preview unavailable")
        widget.details_label.configure(text=details)
        if play_path is not None:
            if media_kind == "image":
                widget.play_btn.configure(
                    text="Preview",
                    command=lambda p=Path(play_path): self._open_image_preview(p),
                )
                widget.stop_btn.pack_forget()
                widget.preview_controls.pack(pady=(0, 12))
                return

            is_audio = media_kind == "audio"
            has_ffplay = find_ffplay() is not None
            widget.play_btn.configure(
                text=("Play audio" if is_audio else "Play video") if has_ffplay
                     else ("Open audio" if is_audio else "Open video"),
                command=lambda p=Path(play_path), k=media_kind: self._play_media(p, k),
            )
            if has_ffplay:
                widget.stop_btn.pack(side="left")
            else:
                widget.stop_btn.pack_forget()
            widget.preview_controls.pack(pady=(0, 12))
        else:
            widget.preview_controls.pack_forget()

    def _write_preview_file(self, data: bytes, suffix: str, label: str) -> Path:
        suffix = suffix if suffix.startswith(".") else f".{suffix}"
        path = Path(self.preview_tmp.name) / f"{label}_{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        return path

    def _play_media(self, path: Path, media_kind: str):
        """Play the selected source/output using ffplay or the OS media player."""
        self._stop_media()
        player = find_ffplay()
        if player:
            command = [player, "-autoexit", "-loglevel", "error", "-window_title",
                       f"{media_kind.title()} preview"]
            if media_kind == "audio":
                command.append("-nodisp")
            command.append(str(path))
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            try:
                self._media_process = subprocess.Popen(command, creationflags=flags)
                return
            except OSError:
                self._media_process = None

        try:
            self._open_with_default_app(path)
        except Exception as exc:
            self.set_status(f"Could not play preview: {exc}", "error")

    @staticmethod
    def _open_with_default_app(path: Path):
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _open_image_preview(self, path: Path):
        try:
            self._open_with_default_app(path)
        except Exception as exc:
            self.set_status(f"Could not open image preview: {exc}", "error")

    def _stop_media(self):
        process = self._media_process
        self._media_process = None
        if process and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=2)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass

    def _on_close(self):
        self._stop_media()
        try:
            self.preview_tmp.cleanup()
        finally:
            self.destroy()

    # ------------------------------------------------------------------ compress logic
    def choose_file(self):
        path = filedialog.askopenfilename(title="Select a file", filetypes=FILETYPES)
        if path:
            self.load_file(Path(path))

    def load_file(self, path: Path):
        if not path.is_file():
            self.set_status(f"Not a file: {path}", "error")
            return
        self._stop_media()
        self.file_path = path
        self.result = None
        self.save_btn.configure(state="disabled")
        self.result_card.grid_remove()
        self.kind = CompressionManager.media_kind(path.suffix)
        self.save_btn.configure(text="Save Image" if self.kind == "image" else "Save Compressed File")
        self.src_name.configure(text=path.name)
        file_size = path.stat().st_size
        self.src_meta.configure(text=f"{(path.suffix or 'unknown').upper().lstrip('.')} · "
                                     f"{fmt_size(file_size)} · {self.kind.title()}")
        details = f"Location: {path.parent}"
        if self.kind == "image":
            try:
                with Image.open(path) as image:
                    details = (f"Format: {image.format or path.suffix[1:].upper()}   ·   "
                               f"Dimensions: {image.width} × {image.height}     "
                               )
            except Exception:
                details = "Image preview is unavailable for this file."
        self.src_details.configure(text=details)
        thumb = make_thumb(path, (136, 112)) if self.kind == "image" else None
        if thumb:
            self.src_thumb.configure(image=thumb, text="")
        else:
            self.src_thumb.configure(image=None, text=self.kind.upper())
        self._set_kind(self.kind)
        self.set_status(f"Loaded {path.name}. Choose an algorithm and press Compress.", "info")

    def _set_kind(self, kind):
        self.quality.set(75 if kind == "image" else 50)
        self.quality_value.configure(text=str(self.quality.get()))
        options = ALGORITHMS[kind]
        self.algo_seg.configure(values=[option[0] for option in options])
        # Images always use the requested educational lossless algorithms.
        self.algo_seg.set(options[0][0])
        self._algo_changed()

    def _current_algo(self):
        label = self.algo_seg.get()
        for option_label, key, compression_type in ALGORITHMS[self.kind]:
            if option_label == label:
                return key, compression_type
        return ALGORITHMS[self.kind][0][1:]

    def _algo_changed(self, _value=None):
        key, compression_type = self._current_algo()
        self.algo_desc.configure(
            text=compression_type,
            text_color=GOOD if compression_type == "Lossless" else WARN,
        )
        uses_quality = key in ("opus", "h264")
        self.quality_slider.configure(
            state="normal" if uses_quality else "disabled",
            progress_color=ACCENT if uses_quality else BORDER,
            button_color=ACCENT if uses_quality else MUTED,
        )
        if uses_quality:
            self.quality_row.grid()
        else:
            self.quality_row.grid_remove()
        self._quality_changed()

    def _quality_changed(self, _value=None):
        self.quality_value.configure(text=str(int(self.quality.get())))

    def start_compress(self):
        if self.busy:
            return
        if not self.file_path:
            self.set_status("Choose a file first.", "warn")
            return
        key, _ = self._current_algo()
        quality = int(self.quality.get())
        path = self.file_path
        self.result_card.grid_remove()
        self.save_btn.configure(state="disabled")
        self.set_busy(True)

        def work():
            try:
                self.events.put(("compressed", path, self.manager.compress_file(path, key, quality)))
            except Exception as exc:
                self.events.put(("error", f"Compression failed: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _show_result(self, path: Path, result):
        self.result = result
        m = result["metrics"]
        orig, comp = m["original_bytes"], m["compressed_bytes"]
        saving = m["saving_percent"]
        self.t_orig.configure(text=fmt_size(orig))
        self.t_comp.configure(text=fmt_size(comp))
        if saving >= 0:
            self.t_save.configure(text=f"{saving:.1f}%", text_color=GOOD)
            self.t_save.caption.configure(text="Space saved" if saving > 0 else "No size increase")
        else:
            self.t_save.configure(text=f"+{-saving:.1f}%", text_color=WARN)
            self.t_save.caption.configure(text="Size increase")
        top = max(orig, comp, 1)
        self.bar_orig.set(orig / top)
        self.bar_comp.set(comp / top)
        meta = result["metadata"]
        algorithm = meta["algorithm"]
        algorithm_type = meta.get("algorithm_metadata", {}).get("compression_type")
        if not algorithm_type:
            algorithm_type = "Lossless" if algorithm in ("huffman", "rle", "shannon-fano", "png") else "Lossy"
        notes = [f"{FRIENDLY.get(algorithm, algorithm)} · {algorithm_type}"]
        notes.append(f"Output: {result['compressed_extension']}")
        if self.kind == "image":
            fallback = meta.get("algorithm_metadata", {}).get("storage_fallback")
            if fallback == "optimized_png":
                notes.append("Optimized PNG fallback · decoded preview shown")
            elif fallback == "original":
                notes.append("Original image kept · selected codec would increase size")
            else:
                notes.append("Lossless pixel stream · decoded preview shown")
        am = meta.get("algorithm_metadata", {})
        if "bitrate_kbps" in am:
            notes.append(f"{am['bitrate_kbps']} kbps")
        if "crf" in am:
            notes.append(f"CRF {am['crf']}" + (f", scale {am['scale']}" if am.get("scale", 1) != 1 else ""))
        if saving < 0:
            notes.append("this file is larger with the selected algorithm")
        self.result_note.configure(text="  ·  ".join(notes))

        self._preview_refs.clear()
        if self.kind == "image":
            # Preview the decoded image, never the binary algorithm stream.
            restored_extension = meta["restored_extension"]
            compressed_preview_path = self._write_preview_file(
                result["restored_bytes"], restored_extension, "image"
            )
            self._set_preview(
                self.prev_orig, path, f"{path.name}  ·  {fmt_size(orig)}",
                play_path=path, media_kind="image",
            )
            compressed_extension = result.get("compressed_extension", ".compressed")
            compressed_name = f"{path.stem}_compressed{compressed_extension}"
            try:
                with Image.open(path) as source_image:
                    dimensions = f"{source_image.width} × {source_image.height}"
            except Exception:
                dimensions = "Dimensions unavailable"
            self._set_preview(
                self.prev_new,
                result["restored_bytes"],
                f"{compressed_name}  ·  {fmt_size(comp)}  ·  {dimensions}  ·  decoded preview",
                play_path=compressed_preview_path,
                media_kind="image",
            )
            self.preview_row.grid()
        elif self.kind in ("audio", "video"):
            suffix = result.get("compressed_extension") or (".ogg" if self.kind == "audio" else ".mp4")
            compressed_preview_path = self._write_preview_file(
                result["compressed_file_bytes"], suffix, self.kind
            )
            try:
                original_summary = get_media_summary(path, self.kind)
            except Exception:
                original_summary = f"{self.kind.title()} preview"
            try:
                compressed_summary = get_media_summary(compressed_preview_path, self.kind)
            except Exception:
                compressed_summary = f"{self.kind.title()} preview"

            if self.kind == "audio":
                try:
                    original_visual = create_audio_waveform(path, color=ACCENT)
                except Exception:
                    original_visual = None
                try:
                    compressed_visual = create_audio_waveform(compressed_preview_path, color=GOOD)
                except Exception:
                    compressed_visual = None
            else:
                try:
                    original_visual = extract_video_frame(path)
                except Exception:
                    original_visual = None
                try:
                    compressed_visual = extract_video_frame(compressed_preview_path)
                except Exception:
                    compressed_visual = None

            self._set_preview(
                self.prev_orig, original_visual,
                f"{path.name}  ·  {fmt_size(orig)}\n{original_summary}",
                play_path=path, media_kind=self.kind,
            )
            compressed_name = f"{path.stem}_compressed{suffix}"
            self._set_preview(
                self.prev_new, compressed_visual,
                f"{compressed_name}  ·  {fmt_size(comp)}\n{compressed_summary}",
                play_path=compressed_preview_path, media_kind=self.kind,
            )
            self.preview_row.grid()
        else:
            self.preview_row.grid_remove()
        self.result_card.grid()
        self.save_btn.configure(state="normal")
        self.after(150, lambda: self._scroll_to_bottom(self.pages["compress"]))
        save_target = "image" if self.kind == "image" else "compressed file"
        self.set_status(f"Compressed {path.name}: {fmt_size(orig)} → {fmt_size(comp)}. "
                        f"Save the {save_target} to keep it.", "ok")

    @staticmethod
    def _scroll_to_bottom(page):
        try:
            page._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    def save_result(self):
        if not self.result or not self.file_path:
            self.set_status("Compress a file first.", "warn")
            return
        if self.kind == "image":
            extension = self.result["metadata"]["restored_extension"]
            output_types = [(f"{extension[1:].upper()} image", f"*{extension}"),
                            ("All files", "*.*")]
            title = "Save image"
        else:
            extension = self.result.get("compressed_extension") or ".compressed"
            output_types = [("Compressed output", f"*{extension}"), ("All files", "*.*")]
            title = "Save compressed file"
        default = f"{self.file_path.stem}_compressed{extension}"
        out = filedialog.asksaveasfilename(
            title=title,
            initialfile=default,
            defaultextension=extension,
            filetypes=output_types,
        )
        if not out:
            return
        try:
            if self.kind == "image":
                self.manager.save_restored_image(self.result, out)
            else:
                self.manager.save_compressed(self.result, out)
            self.set_status(f"Saved {Path(out).name}", "success")
        except Exception as exc:
            self.set_status(f"Could not save: {exc}", "error")

    # ------------------------------------------------------------------ background events
    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "compressed":
                    self.set_busy(False)
                    self._show_result(event[1], event[2])
                elif kind == "error":
                    self.set_busy(False)
                    self.set_status(event[1].splitlines()[0][:200], "error")
        except queue.Empty:
            pass
        self.after(80, self._poll_events)
