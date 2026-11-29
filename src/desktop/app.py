"""Presentation only: fields -> HTTP worker -> queue -> main-thread widgets."""

import json
import logging
import os
import queue
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk

from .client import ApiClient, ApiError

FIELDS = [
    ("event_date", "Дата наблюдения (ISO 8601, UTC)"),
    ("sex", "Пол птицы"),
    ("decimal_latitude", "Широта, градусы"),
    ("decimal_longitude", "Долгота, градусы"),
    ("coordinate_uncertainty_in_meters", "Неопределённость координат, м"),
    ("seconds_since_previous", "Интервал после предыдущей точки, с"),
    ("dynamic_properties", "Метаданные прибора (JSON)"),
    ("sampling_effort", "Интервал регистрации (JSON)"),
]


class App(tk.Tk):
    def __init__(self, client=None):
        super().__init__()
        self.client = client or ApiClient(os.getenv("API_URL", "http://127.0.0.1:8000"))
        self.title("ЛР4 · GPS наблюдения чаек INBO")
        self.geometry("1140x780")
        self.minsize(920, 700)
        self.configure(background="#f4f6f8")
        self.results = queue.Queue()
        self.pending = False
        self.initialized = False
        self.closed = False
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f6f8")
        style.configure("TLabel", background="#f4f6f8", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 8))
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("TLabelframe", background="#f4f6f8")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        header = ttk.Frame(self, padding=(20, 14, 20, 6))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="GPS наблюдения чаек", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text=f"INBO  •  Сервер: {self.client.base_url}").pack(anchor="w", pady=4)
        self.scope = tk.StringVar(
            value="Нажмите «Состояние», чтобы получить пример и список групп."
        )
        ttk.Label(self, textvariable=self.scope, wraplength=1080).grid(
            row=1, column=0, sticky="ew", padx=20, pady=(0, 8)
        )
        body = ttk.Frame(self, padding=(20, 0, 20, 10))
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1, minsize=410)
        body.columnconfigure(1, weight=2, minsize=460)
        body.rowconfigure(0, weight=1)
        form = ttk.LabelFrame(body, text="Предсказание вида", padding=12)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        form.columnconfigure(0, weight=1)
        self.fields = {}
        row = 0
        for name, label in FIELDS:
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=(3, 2))
            if name in ("dynamic_properties", "sampling_effort"):
                widget = tk.Text(
                    form,
                    height=3 if name == "dynamic_properties" else 2,
                    width=44,
                    wrap="word",
                    font=("Consolas", 10),
                    relief="solid",
                    borderwidth=1,
                )
            elif name == "sex":
                widget = ttk.Combobox(form, state="readonly", font=("Segoe UI", 10))
            else:
                widget = ttk.Entry(form, font=("Segoe UI", 10))
            widget.grid(row=row + 1, column=0, sticky="ew", pady=(0, 3))
            self.fields[name] = widget
            row += 2
        self.buttons = {}
        self.buttons["predict"] = ttk.Button(form, text="Предсказать вид", command=self.on_predict)
        self.buttons["predict"].grid(row=row, column=0, sticky="ew", pady=(10, 0))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)
        controls = ttk.LabelFrame(right, text="Сервис и статистика", padding=12)
        controls.grid(row=0, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)
        self.buttons["health"] = ttk.Button(controls, text="Состояние", command=self.on_health)
        self.buttons["health"].grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(controls, text="Вид птицы для статистики высоты").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(12, 3)
        )
        self.group = ttk.Combobox(controls, font=("Segoe UI", 10))
        self.group.grid(row=2, column=0, sticky="ew", padx=(0, 8))
        self.buttons["group"] = ttk.Button(controls, text="Статистика", command=self.on_group)
        self.buttons["group"].grid(row=2, column=1)
        self.limit = ttk.Spinbox(controls, from_=1, to=10, width=5)
        self.limit.set("5")
        self.limit.grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.buttons["top"] = ttk.Button(controls, text="Топ признаков", command=self.on_top)
        self.buttons["top"].grid(row=3, column=1, pady=(10, 0))
        ttk.Label(right, text="Ответ сервера").grid(row=1, column=0, sticky="w", pady=(12, 4))
        self.output = scrolledtext.ScrolledText(
            right, width=50, wrap="word", font=("Consolas", 11), state="disabled"
        )
        self.output.grid(row=2, column=0, sticky="nsew")
        footer = ttk.Frame(self, padding=(20, 0, 20, 12))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value="Готово")
        ttk.Label(footer, textvariable=self.status, wraplength=900).grid(
            row=0, column=0, sticky="w"
        )
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=130)
        self.progress.grid(row=0, column=1, padx=(10, 0))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.poll)
        self.after(150, self.on_health)

    def show(self, text):
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

    def start(self, kind, call):
        if self.pending:
            return
        self.pending = True
        for button in self.buttons.values():
            button.configure(state="disabled")
        self.progress.start(50)
        self.status.set("Запрос отправлен… Окно доступно, ожидаем ответ.")
        threading.Thread(target=self.run, args=(kind, call), daemon=True).start()

    def run(self, kind, call):
        try:
            self.results.put((kind, call(), None))
        except ApiError as error:
            self.results.put((kind, None, str(error)))
        except Exception:
            logging.getLogger(__name__).exception("Desktop response handling failed")
            self.results.put(
                (kind, None, "Не удалось обработать ответ. Проверьте API_URL и сервис.")
            )

    def poll(self):
        if self.closed:
            return
        try:
            kind, payload, error = self.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.pending = False
            self.progress.stop()
            for button in self.buttons.values():
                button.configure(state="normal")
            if error:
                self.show(error)
                self.status.set(error)
            else:
                self.show(json.dumps(payload, ensure_ascii=False, indent=2))
                self.status.set("Ответ получен")
                if kind == "health" and not self.initialized:
                    self.fill_example(payload)
        self.after(100, self.poll)

    def fill_example(self, payload):
        self.group["values"] = payload["groups"]
        if payload["groups"]:
            self.group.set(payload["groups"][0])
        self.fields["sex"]["values"] = payload["sex_options"]
        for name, value in payload["input_example"].items():
            widget = self.fields[name]
            text = "" if value is None else str(value)
            if isinstance(widget, tk.Text):
                widget.delete("1.0", "end")
                widget.insert("1.0", text)
            elif isinstance(widget, ttk.Combobox):
                widget.set(text)
            else:
                widget.delete(0, "end")
                widget.insert(0, text)
        self.scope.set(payload["scope"])
        self.initialized = True

    def on_health(self):
        self.start("health", self.client.health)

    def on_group(self):
        name = self.group.get()
        self.start("group", lambda: self.client.group_stats(name))

    def on_top(self):
        limit = self.limit.get()
        self.start("top", lambda: self.client.top_features(limit))

    def on_predict(self):
        # Leave numeric validation to Pydantic; even 'abc' reaches HTTP 422.
        payload = {
            name: (widget.get("1.0", "end-1c") if isinstance(widget, tk.Text) else widget.get())
            for name, widget in self.fields.items()
        }
        if payload["seconds_since_previous"] == "":
            payload["seconds_since_previous"] = None
        self.start("predict", lambda: self.client.predict(payload))

    def close(self):
        self.closed = True
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
