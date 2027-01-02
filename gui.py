"""AI 单词卡片生成与背诵助手：Tkinter 图形界面。

运行：python gui.py
界面只使用 Python 标准库，复用现有 OllamaClient 与 WordLibrary。
"""

from __future__ import annotations

import queue
import random
import sys
import threading
from pathlib import Path
from typing import Any, Callable

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from config import ConfigError, Settings
from desktop_logic import (
    ImportFileError,
    ImportPlan,
    filter_cards,
    pick_review_card,
    read_import_plan,
    summarize_results,
)
from llm_client import (
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
    OllamaClient,
)
from main import normalize_english_word
from storage import (
    DuplicateWordError,
    StorageError,
    WordLibrary,
    WordNotFoundError,
)


# 配色
BG = "#F3F6FA"
CARD = "#FFFFFF"
NAVY = "#14263D"
NAVY_SOFT = "#1E3A59"
TEXT = "#1F2937"
MUTED = "#66768B"
BORDER = "#DCE4EE"
ACCENT = "#2F80ED"
ACCENT_DARK = "#1E65C4"
ACCENT_SOFT = "#EAF2FF"
SUCCESS = "#159568"
SUCCESS_DARK = "#0D7350"
SUCCESS_SOFT = "#E8F7F0"
DANGER = "#BC4C4C"


class WordCardDesktop:
    """桌面窗口，负责界面呈现和把操作转交给现有业务模块。"""

    NAV_ITEMS = [
        ("home", "学习概览"),
        ("add", "添加单词"),
        ("library", "我的词库"),
        ("review", "背诵模式"),
    ]

    PAGE_META = {
        "home": ("学习概览", "看看背诵进度，从任意一个环节开始。"),
        "add": ("添加单词", "手动生成一张卡片，或从 txt 清单批量导入。"),
        "library": ("我的词库", "搜索和筛选已经保存的全部单词卡片。"),
        "review": ("背诵模式", "先回忆单词，再翻到背面核对，确认后标记已掌握。"),
    }

    def __init__(
        self,
        root: tk.Tk,
        settings: Settings,
        client: Any,
        library: WordLibrary,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self.root = root
        self.settings = settings
        self.client = client
        self.library = library
        self.rng = rng if rng is not None else random.Random()

        self.busy = False
        self.closing = False
        self.current_page = "home"
        self.current_card: dict[str, Any] | None = None
        self.revealed = False
        self._tasks: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._guards: list[tk.Widget] = []
        self._poll_job: str | None = None

        self.font_family = self._choose_font()
        self.mono_family = self._choose_mono_font()
        self._setup_window()
        self._setup_variables()
        self._setup_style()
        self._build_sidebar()
        self._build_main()
        self._build_home_page()
        self._build_add_page()
        self._build_library_page()
        self._build_review_page()
        self._refresh_all()
        self._show_page("home")
        self._poll_tasks()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ 外观

    def _choose_font(self) -> str:
        families = set(tkfont.families(self.root))
        for name in ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "TkDefaultFont"):
            if name in families:
                return name
        return "TkDefaultFont"

    def _choose_mono_font(self) -> str:
        families = set(tkfont.families(self.root))
        for name in ("Cascadia Mono", "Consolas", "Courier New"):
            if name in families:
                return name
        return "TkFixedFont"

    def _setup_window(self) -> None:
        self.root.title("AI 单词卡片生成与背诵助手")
        self.root.configure(bg=BG)
        self.root.minsize(1020, 700)
        width, height = 1200, 820
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        x = max((screen_w - width) // 2, 0)
        y = max((screen_h - height) // 2, 0)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=0)
        self.root.grid_columnconfigure(0, weight=0)
        self.root.grid_columnconfigure(1, weight=1)

    def _setup_variables(self) -> None:
        self.page_title_var = tk.StringVar()
        self.page_subtitle_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪")
        self.db_info_var = tk.StringVar()
        self.total_var = tk.StringVar(value="0")
        self.due_var = tk.StringVar(value="0")
        self.mastered_var = tk.StringVar(value="0")
        self.word_var = tk.StringVar()
        self.add_hint_var = tk.StringVar(value="输入一个英文单词，例如 apple；重复词不会再次添加。")
        self.result_word_var = tk.StringVar(value="等待生成")
        self.result_phonetic_var = tk.StringVar(value="")
        self.result_meaning_var = tk.StringVar(value="")
        self.result_example_var = tk.StringVar(value="")
        self.result_tip_var = tk.StringVar(value="")
        self.search_var = tk.StringVar()
        self.filter_var = tk.StringVar(value="全部")
        self.library_count_var = tk.StringVar(value="")
        self.front_word_var = tk.StringVar()
        self.back_word_var = tk.StringVar()
        self.back_phonetic_var = tk.StringVar()
        self.back_meaning_var = tk.StringVar()
        self.back_example_var = tk.StringVar()
        self.back_tip_var = tk.StringVar()
        self.review_message_var = tk.StringVar()
        self.empty_title_var = tk.StringVar()
        self.empty_subtitle_var = tk.StringVar()

    def _setup_style(self) -> None:
        self.style = ttk.Style(self.root)
        if "clam" in self.style.theme_names():
            self.style.theme_use("clam")
        font = self.font_family
        self.style.configure("TButton", font=(font, 10), padding=(15, 9))
        self.style.configure(
            "Accent.TButton",
            font=(font, 10, "bold"),
            padding=(18, 10),
            background=ACCENT,
            foreground="#FFFFFF",
            borderwidth=0,
            focusthickness=0,
        )
        self.style.map(
            "Accent.TButton",
            background=[("disabled", "#A8C5ED"), ("active", ACCENT_DARK)],
            foreground=[("disabled", "#F6F9FF")],
        )
        self.style.configure(
            "Secondary.TButton",
            font=(font, 10),
            padding=(16, 9),
            background="#FFFFFF",
            foreground=TEXT,
            bordercolor="#C9D4E1",
            lightcolor="#C9D4E1",
            darkcolor="#C9D4E1",
            borderwidth=1,
        )
        self.style.map(
            "Secondary.TButton",
            background=[("disabled", "#F1F4F8"), ("active", "#F5F9FF")],
            foreground=[("disabled", "#9CA8B7")],
        )
        self.style.configure(
            "Success.TButton",
            font=(font, 10, "bold"),
            padding=(18, 10),
            background=SUCCESS,
            foreground="#FFFFFF",
            borderwidth=0,
            focusthickness=0,
        )
        self.style.map(
            "Success.TButton",
            background=[("disabled", "#A6D7C4"), ("active", SUCCESS_DARK)],
            foreground=[("disabled", "#F4FCF8")],
        )
        self.style.configure(
            "Danger.TButton",
            font=(font, 10),
            padding=(15, 9),
            background="#FFFFFF",
            foreground=DANGER,
            bordercolor="#E4C4C4",
        )
        self.style.map(
            "Danger.TButton",
            background=[("disabled", "#F8F2F2"), ("active", "#FFF4F4")],
            foreground=[("disabled", "#CFB1B1")],
        )
        self.style.configure(
            "Word.TEntry",
            font=(font, 17),
            padding=(11, 9),
            fieldbackground="#FFFFFF",
            bordercolor="#C6D2DF",
            lightcolor="#C6D2DF",
            darkcolor="#C6D2DF",
        )
        self.style.configure(
            "Search.TEntry",
            font=(font, 10),
            padding=(9, 7),
            fieldbackground="#FFFFFF",
            bordercolor="#CBD6E2",
            lightcolor="#CBD6E2",
            darkcolor="#CBD6E2",
        )
        self.style.configure(
            "Search.TCombobox",
            font=(font, 10),
            padding=(8, 6),
            fieldbackground="#FFFFFF",
        )
        self.style.configure(
            "Treeview",
            font=(font, 10),
            rowheight=32,
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground=TEXT,
            borderwidth=0,
        )
        self.style.configure(
            "Treeview.Heading",
            font=(font, 10, "bold"),
            background="#EEF3F9",
            foreground="#41546A",
            padding=(8, 7),
            relief="flat",
        )
        self.style.map("Treeview", background=[("selected", ACCENT_SOFT)], foreground=[("selected", TEXT)])
        self.style.configure(
            "Status.Horizontal.TProgressbar",
            troughcolor="#E7EDF5",
            background=ACCENT,
            borderwidth=0,
            thickness=6,
        )

    def _white_card(self, parent: tk.Widget, **kwargs: Any) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            **kwargs,
        )

    # ------------------------------------------------------------------ 布局

    def _build_sidebar(self) -> None:
        sidebar = tk.Frame(self.root, bg=NAVY, width=228)
        sidebar.grid(row=0, column=0, rowspan=2, sticky="ns")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(2, weight=1)

        brand = tk.Frame(sidebar, bg=NAVY)
        brand.grid(row=0, column=0, sticky="ew", padx=22, pady=(26, 18))
        tk.Label(
            brand,
            text="AI 单词卡片",
            font=(self.font_family, 21, "bold"),
            bg=NAVY,
            fg="#FFFFFF",
        ).pack(anchor="w")
        tk.Label(
            brand,
            text="生成与背诵助手",
            font=(self.font_family, 15),
            bg=NAVY,
            fg="#C7D7E9",
        ).pack(anchor="w", pady=(0, 10))
        tk.Label(
            brand,
            text="第五题 · 图形界面",
            font=(self.font_family, 9),
            bg="#223E5C",
            fg="#BBD6F2",
            padx=9,
            pady=3,
        ).pack(anchor="w")

        divider = tk.Frame(sidebar, bg="#294764", height=1)
        divider.grid(row=0, column=0, sticky="sew", padx=18)

        nav = tk.Frame(sidebar, bg=NAVY)
        nav.grid(row=1, column=0, sticky="ew", pady=18)
        self.nav_buttons: dict[str, tk.Button] = {}
        for key, label in self.NAV_ITEMS:
            button = tk.Button(
                nav,
                text=label,
                command=lambda page=key: self._show_page(page),
                font=(self.font_family, 11),
                bg=NAVY,
                fg="#C7D7E9",
                activebackground=NAVY_SOFT,
                activeforeground="#FFFFFF",
                disabledforeground="#71839A",
                relief="flat",
                borderwidth=0,
                highlightthickness=0,
                anchor="w",
                padx=24,
                pady=12,
                cursor="hand2",
            )
            button.pack(fill="x", padx=12, pady=3)
            self.nav_buttons[key] = button
            self._guard(button)

        footer = tk.Frame(sidebar, bg=NAVY)
        footer.grid(row=3, column=0, sticky="sew", padx=22, pady=22)
        tk.Label(
            footer,
            text="本地生成模型",
            font=(self.font_family, 9),
            bg=NAVY,
            fg="#8198B2",
        ).pack(anchor="w")
        tk.Label(
            footer,
            text=self.settings.model,
            font=(self.font_family, 10, "bold"),
            bg=NAVY,
            fg="#E8F0F8",
            wraplength=184,
            justify="left",
        ).pack(anchor="w", pady=(4, 12))
        tk.Label(
            footer,
            text="Ollama · 仅在本机运行",
            font=(self.font_family, 9),
            bg=NAVY,
            fg="#91A6BD",
        ).pack(anchor="w")

    def _build_main(self) -> None:
        main = tk.Frame(self.root, bg=BG)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_rowconfigure(1, weight=1)
        main.grid_columnconfigure(0, weight=1)

        header = tk.Frame(main, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=30, pady=(22, 12))
        left = tk.Frame(header, bg=BG)
        left.pack(side="left", fill="x", expand=True)
        tk.Label(
            left,
            textvariable=self.page_title_var,
            font=(self.font_family, 22, "bold"),
            bg=BG,
            fg=TEXT,
        ).pack(anchor="w")
        tk.Label(
            left,
            textvariable=self.page_subtitle_var,
            font=(self.font_family, 10),
            bg=BG,
            fg=MUTED,
        ).pack(anchor="w", pady=(4, 0))
        chip = tk.Label(
            header,
            text="本地 Ollama",
            font=(self.font_family, 9, "bold"),
            bg=ACCENT_SOFT,
            fg=ACCENT_DARK,
            padx=12,
            pady=6,
        )
        chip.pack(side="right", anchor="n", pady=(3, 0))

        self.page_host = tk.Frame(main, bg=BG)
        self.page_host.grid(row=1, column=0, sticky="nsew", padx=30, pady=(0, 18))
        self.page_host.grid_rowconfigure(0, weight=1)
        self.page_host.grid_columnconfigure(0, weight=1)
        self.pages: dict[str, tk.Frame] = {}
        for name, _ in self.NAV_ITEMS:
            page = tk.Frame(self.page_host, bg=BG)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = page

        status = tk.Frame(
            self.root,
            bg=CARD,
            height=38,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        status.grid(row=1, column=1, sticky="ew")
        status.grid_propagate(False)
        tk.Label(
            status,
            textvariable=self.status_var,
            font=(self.font_family, 9),
            bg=CARD,
            fg="#4E6075",
            anchor="w",
        ).pack(side="left", fill="x", expand=True, padx=20)
        tk.Label(
            status,
            textvariable=self.db_info_var,
            font=(self.font_family, 9),
            bg=CARD,
            fg="#7A899A",
        ).pack(side="right", padx=(8, 20))
        self.progress = ttk.Progressbar(
            status,
            mode="indeterminate",
            length=100,
            style="Status.Horizontal.TProgressbar",
        )
        self.progress.pack(side="right", padx=8)

    def _build_home_page(self) -> None:
        page = self.pages["home"]
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        stats = tk.Frame(page, bg=BG)
        stats.grid(row=0, column=0, sticky="ew")
        for idx in range(3):
            stats.grid_columnconfigure(idx, weight=1, uniform="stats")
        stat_specs = [
            ("词库总数", self.total_var, ACCENT),
            ("待背诵", self.due_var, "#E29A2D"),
            ("已掌握", self.mastered_var, SUCCESS),
        ]
        for idx, (title, variable, color) in enumerate(stat_specs):
            card = self._white_card(stats)
            card.grid(
                row=0,
                column=idx,
                sticky="ew",
                padx=(0 if idx == 0 else 7, 0 if idx == 2 else 7),
            )
            tk.Frame(card, bg=color, height=4).pack(fill="x")
            tk.Label(
                card,
                text=title,
                font=(self.font_family, 10),
                bg=CARD,
                fg=MUTED,
            ).pack(anchor="w", padx=18, pady=(15, 0))
            tk.Label(
                card,
                textvariable=variable,
                font=(self.font_family, 28, "bold"),
                bg=CARD,
                fg=TEXT,
            ).pack(anchor="w", padx=18, pady=(2, 14))

        quick = self._white_card(page)
        quick.grid(row=1, column=0, sticky="ew", pady=(14, 14))
        tk.Label(
            quick,
            text="接下来做什么？",
            font=(self.font_family, 12, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 10))
        actions = tk.Frame(quick, bg=CARD)
        actions.pack(fill="x", padx=20, pady=(0, 18))
        add_btn = ttk.Button(
            actions,
            text="添加新单词",
            style="Accent.TButton",
            command=lambda: self._show_page("add", focus_entry=True),
        )
        add_btn.pack(side="left", padx=(0, 10))
        start_btn = ttk.Button(
            actions,
            text="开始背诵",
            style="Secondary.TButton",
            command=lambda: self._show_page("review"),
        )
        start_btn.pack(side="left", padx=5)
        import_btn = ttk.Button(
            actions,
            text="导入 TXT 清单",
            style="Secondary.TButton",
            command=self._choose_import,
        )
        import_btn.pack(side="left", padx=5)
        self._guard(add_btn)
        self._guard(start_btn)
        self._guard(import_btn)

        recent = self._white_card(page)
        recent.grid(row=2, column=0, sticky="nsew")
        tk.Label(
            recent,
            text="最近添加",
            font=(self.font_family, 12, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 8))
        table_wrap = tk.Frame(recent, bg=CARD)
        table_wrap.pack(fill="both", expand=True, padx=20, pady=(0, 18))
        self.recent_tree = ttk.Treeview(
            table_wrap,
            columns=("word", "meaning", "status"),
            show="headings",
            height=5,
            selectmode="none",
        )
        for column, text, width in [
            ("word", "单词", 170),
            ("meaning", "中文释义", 420),
            ("status", "状态", 110),
        ]:
            self.recent_tree.heading(column, text=text, anchor="w")
            self.recent_tree.column(column, width=width, anchor="w")
        self.recent_tree.pack(side="left", fill="both", expand=True)
        self.recent_tree.tag_configure("mastered", foreground=SUCCESS_DARK)
        self.recent_tree.tag_configure("due", foreground=TEXT)
        self.recent_empty_label = tk.Label(
            table_wrap,
            text="还没有单词卡。点击“添加新单词”开始吧。",
            font=(self.font_family, 11),
            bg=CARD,
            fg=MUTED,
            anchor="center",
        )

    def _build_add_page(self) -> None:
        page = self.pages["add"]
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)

        input_card = self._white_card(page)
        input_card.grid(row=0, column=0, sticky="ew")
        tk.Label(
            input_card,
            text="输入一个英文单词",
            font=(self.font_family, 12, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=22, pady=(18, 10))
        row = tk.Frame(input_card, bg=CARD)
        row.pack(fill="x", padx=22)
        self.word_entry = ttk.Entry(
            row,
            textvariable=self.word_var,
            style="Word.TEntry",
            width=28,
        )
        self.word_entry.pack(side="left", fill="x", expand=True)
        self.generate_button = ttk.Button(
            row,
            text="生成单词卡",
            style="Accent.TButton",
            command=self._add_word,
        )
        self.generate_button.pack(side="left", padx=(10, 0))
        self._guard(self.word_entry)
        self._guard(self.generate_button)
        self.word_entry.bind("<Return>", lambda _event: self._add_word())
        self.add_hint_label = tk.Label(
            input_card,
            textvariable=self.add_hint_var,
            font=(self.font_family, 9),
            bg=CARD,
            fg=MUTED,
            wraplength=760,
            justify="left",
        )
        self.add_hint_label.pack(anchor="w", padx=22, pady=(8, 18))

        import_card = self._white_card(page)
        import_card.grid(row=1, column=0, sticky="ew", pady=(12, 12))
        import_text = tk.Frame(import_card, bg=CARD)
        import_text.pack(side="left", fill="x", expand=True, padx=22, pady=14)
        tk.Label(
            import_text,
            text="从 TXT 清单批量导入",
            font=(self.font_family, 11, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w")
        tk.Label(
            import_text,
            text="每行一个英文单词；自动忽略空行、重复词和无效内容。",
            font=(self.font_family, 9),
            bg=CARD,
            fg=MUTED,
        ).pack(anchor="w", pady=(3, 0))
        self.import_button = ttk.Button(
            import_card,
            text="选择 TXT 清单",
            style="Secondary.TButton",
            command=self._choose_import,
        )
        self.import_button.pack(side="right", padx=20)
        self._guard(self.import_button)

        result = self._white_card(page)
        result.grid(row=2, column=0, sticky="nsew")
        tk.Label(
            result,
            text="单词卡预览",
            font=(self.font_family, 10, "bold"),
            bg=CARD,
            fg=ACCENT_DARK,
        ).pack(anchor="w", padx=24, pady=(18, 4))
        tk.Label(
            result,
            textvariable=self.result_word_var,
            font=(self.font_family, 25, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(anchor="w", padx=24)
        tk.Label(
            result,
            textvariable=self.result_phonetic_var,
            font=(self.font_family, 12),
            bg=CARD,
            fg=MUTED,
        ).pack(anchor="w", padx=24, pady=(2, 8))
        tk.Label(
            result,
            textvariable=self.result_meaning_var,
            font=(self.font_family, 15),
            bg=CARD,
            fg=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 8))
        tk.Frame(result, bg="#EDF1F6", height=1).pack(fill="x", padx=24, pady=5)
        tk.Label(
            result,
            text="例句",
            font=(self.font_family, 9, "bold"),
            bg=CARD,
            fg=ACCENT_DARK,
        ).pack(anchor="w", padx=24, pady=(8, 2))
        tk.Label(
            result,
            textvariable=self.result_example_var,
            font=(self.font_family, 11),
            bg=CARD,
            fg=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=24)
        tk.Label(
            result,
            text="用法提醒",
            font=(self.font_family, 9, "bold"),
            bg=CARD,
            fg=ACCENT_DARK,
        ).pack(anchor="w", padx=24, pady=(10, 2))
        tk.Label(
            result,
            textvariable=self.result_tip_var,
            font=(self.font_family, 11),
            bg=CARD,
            fg=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 20))

    def _build_library_page(self) -> None:
        page = self.pages["library"]
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)

        toolbar = tk.Frame(page, bg=BG)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        tk.Label(
            toolbar,
            text="搜索",
            font=(self.font_family, 10),
            bg=BG,
            fg=MUTED,
        ).pack(side="left")
        self.search_entry = ttk.Entry(
            toolbar,
            textvariable=self.search_var,
            style="Search.TEntry",
            width=30,
        )
        self.search_entry.pack(side="left", padx=(8, 12))
        self._guard(self.search_entry)
        self.search_var.trace_add("write", lambda *_args: self._refresh_library())
        self.status_filter = ttk.Combobox(
            toolbar,
            textvariable=self.filter_var,
            values=("全部", "未掌握", "已掌握"),
            state="readonly",
            width=10,
            style="Search.TCombobox",
        )
        self.status_filter.pack(side="left")
        self.status_filter.bind("<<ComboboxSelected>>", lambda _event: self._refresh_library())
        self._guard(self.status_filter)
        tk.Label(
            toolbar,
            textvariable=self.library_count_var,
            font=(self.font_family, 10),
            bg=BG,
            fg=MUTED,
        ).pack(side="right")

        table_card = self._white_card(page)
        table_card.grid(row=1, column=0, sticky="nsew")
        table_card.grid_rowconfigure(0, weight=1)
        table_card.grid_columnconfigure(0, weight=1)
        self.library_tree = ttk.Treeview(
            table_card,
            columns=("word", "phonetic", "meaning", "status"),
            show="headings",
            selectmode="browse",
            height=14,
        )
        for column, text, width, stretch in [
            ("word", "单词", 170, False),
            ("phonetic", "音标", 170, False),
            ("meaning", "中文释义", 320, True),
            ("status", "状态", 95, False),
        ]:
            self.library_tree.heading(column, text=text, anchor="w")
            self.library_tree.column(column, width=width, minwidth=80, stretch=stretch, anchor="w")
        self.library_tree.grid(row=0, column=0, sticky="nsew", padx=(1, 0), pady=1)
        scrollbar = ttk.Scrollbar(table_card, orient="vertical", command=self.library_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=1)
        self.library_tree.configure(yscrollcommand=scrollbar.set)
        self.library_tree.tag_configure("mastered", foreground=SUCCESS_DARK)
        self.library_tree.tag_configure("due", foreground=TEXT)
        self.library_empty_label = tk.Label(
            table_card,
            text="词库为空",
            font=(self.font_family, 12),
            bg=CARD,
            fg=MUTED,
        )

    def _build_review_page(self) -> None:
        page = self.pages["review"]

        self.review_card = self._white_card(page)
        self.review_card.pack(fill="both", expand=True, pady=(0, 14), padx=26)
        self.review_card.grid_rowconfigure(0, weight=1)
        self.review_card.grid_columnconfigure(0, weight=1)

        self.front_frame = tk.Frame(self.review_card, bg=CARD)
        self.back_frame = tk.Frame(self.review_card, bg=CARD)
        self.empty_frame = tk.Frame(self.review_card, bg=CARD)
        for frame in (self.front_frame, self.back_frame, self.empty_frame):
            frame.grid(row=0, column=0, sticky="nsew")

        tk.Label(
            self.front_frame,
            text="正面",
            font=(self.font_family, 10, "bold"),
            bg=ACCENT_SOFT,
            fg=ACCENT_DARK,
            padx=11,
            pady=4,
        ).pack(anchor="w", padx=34, pady=(26, 0))
        self.front_word_label = tk.Label(
            self.front_frame,
            textvariable=self.front_word_var,
            font=(self.font_family, 48, "bold"),
            bg=CARD,
            fg=TEXT,
        )
        self.front_word_label.pack(expand=True)

        tk.Label(
            self.back_frame,
            text="背面",
            font=(self.font_family, 10, "bold"),
            bg=SUCCESS_SOFT,
            fg=SUCCESS_DARK,
            padx=11,
            pady=4,
        ).pack(anchor="w", padx=36, pady=(22, 8))
        head = tk.Frame(self.back_frame, bg=CARD)
        head.pack(fill="x", padx=36)
        tk.Label(
            head,
            textvariable=self.back_word_var,
            font=(self.font_family, 25, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(side="left")
        tk.Label(
            head,
            textvariable=self.back_phonetic_var,
            font=(self.font_family, 12),
            bg=CARD,
            fg=MUTED,
        ).pack(side="left", padx=(14, 0), pady=(8, 0))
        tk.Label(
            self.back_frame,
            textvariable=self.back_meaning_var,
            font=(self.font_family, 16, "bold"),
            bg=CARD,
            fg=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=36, pady=(8, 6))
        tk.Frame(self.back_frame, bg="#EDF1F6", height=1).pack(fill="x", padx=36, pady=4)
        tk.Label(
            self.back_frame,
            text="EXAMPLE  例句",
            font=(self.font_family, 9, "bold"),
            bg=CARD,
            fg=ACCENT_DARK,
        ).pack(anchor="w", padx=36, pady=(7, 2))
        tk.Label(
            self.back_frame,
            textvariable=self.back_example_var,
            font=(self.font_family, 11),
            bg=CARD,
            fg=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=36)
        tk.Label(
            self.back_frame,
            text="TIP  用法提醒",
            font=(self.font_family, 9, "bold"),
            bg=CARD,
            fg=ACCENT_DARK,
        ).pack(anchor="w", padx=36, pady=(8, 2))
        tk.Label(
            self.back_frame,
            textvariable=self.back_tip_var,
            font=(self.font_family, 11),
            bg=CARD,
            fg=TEXT,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=36, pady=(0, 12))

        tk.Label(
            self.empty_frame,
            textvariable=self.empty_title_var,
            font=(self.font_family, 22, "bold"),
            bg=CARD,
            fg=TEXT,
        ).pack(expand=True)
        tk.Label(
            self.empty_frame,
            textvariable=self.empty_subtitle_var,
            font=(self.font_family, 11),
            bg=CARD,
            fg=MUTED,
            wraplength=620,
            justify="center",
        ).pack(anchor="n", pady=(0, 80))

        controls = tk.Frame(page, bg=BG)
        controls.pack(fill="x", padx=26)
        self.reveal_button = ttk.Button(
            controls,
            text="显示答案",
            style="Accent.TButton",
            command=self._toggle_answer,
        )
        self.reveal_button.pack(side="left")
        self.know_button = ttk.Button(
            controls,
            text="标记已掌握",
            style="Success.TButton",
            command=self._mark_current_mastered,
        )
        self.know_button.pack(side="left", padx=(10, 0))
        self.next_button = ttk.Button(
            controls,
            text="换一张",
            style="Secondary.TButton",
            command=lambda: self._draw_review(exclude_current=True),
        )
        self.next_button.pack(side="left", padx=(10, 0))
        self.reset_button = ttk.Button(
            controls,
            text="清空掌握标记",
            style="Danger.TButton",
            command=self._reset_mastered,
        )
        self.reset_button.pack(side="right")
        for widget in (
            self.reveal_button,
            self.know_button,
            self.next_button,
            self.reset_button,
        ):
            self._guard(widget)

        tk.Label(
            page,
            textvariable=self.review_message_var,
            font=(self.font_family, 10),
            bg=BG,
            fg=MUTED,
        ).pack(anchor="w", padx=28, pady=(12, 2))

    # ------------------------------------------------------------------ 任务调度

    def _guard(self, widget: tk.Widget) -> None:
        self._guards.append(widget)

    def _set_widget_enabled(self, widget: tk.Widget, enabled: bool) -> None:
        if isinstance(widget, ttk.Combobox):
            widget.configure(state="readonly" if enabled else "disabled")
        elif isinstance(widget, (ttk.Button, ttk.Entry)):
            widget.state(["!disabled"] if enabled else ["disabled"])
        else:
            widget.configure(state=tk.NORMAL if enabled else tk.DISABLED)

    def _set_busy(self, busy: bool, status: str | None = None) -> None:
        self.busy = busy
        for widget in self._guards:
            self._set_widget_enabled(widget, not busy)
        if busy:
            self.progress.start(12)
            self.root.configure(cursor="watch")
            if status:
                self.status_var.set(status)
        else:
            self.progress.stop()
            self.root.configure(cursor="")
            self._refresh_review_controls()

    def _start_task(
        self,
        status: str,
        worker: Callable[[], Any],
        on_success: Callable[[Any], None],
        error_title: str,
    ) -> None:
        if self.busy:
            return
        self._set_busy(True, status)

        def run() -> None:
            try:
                result = worker()
            except Exception as exc:  # 线程只传递结果，不直接操作 Tk。
                self._tasks.put(("error", (error_title, exc)))
            else:
                self._tasks.put(("ok", (on_success, result)))

        threading.Thread(target=run, name="word-card-task", daemon=True).start()

    def _poll_tasks(self) -> None:
        if self.closing:
            return
        while True:
            try:
                kind, payload = self._tasks.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self.status_var.set(str(payload))
                continue
            self._set_busy(False)
            if kind == "ok":
                callback, result = payload
                try:
                    callback(result)
                except Exception as exc:
                    self._show_error("界面更新失败", exc)
            else:
                title, exc = payload
                self._show_error(title, exc)
        self._poll_job = self.root.after(80, self._poll_tasks)

    def _show_error(self, title: str, exc: Exception) -> None:
        message = str(exc) or type(exc).__name__
        self.status_var.set(f"{title}：{message}")
        messagebox.showerror(title, message, parent=self.root)

    def _post_progress(self, message: str) -> None:
        self._tasks.put(("progress", message))

    # ------------------------------------------------------------------ 导航

    def _show_page(self, name: str, *, focus_entry: bool = False) -> None:
        if self.busy:
            return
        self.current_page = name
        title, subtitle = self.PAGE_META[name]
        self.page_title_var.set(title)
        self.page_subtitle_var.set(subtitle)
        self.pages[name].tkraise()
        for key, button in self.nav_buttons.items():
            active = key == name
            button.configure(
                bg=ACCENT if active else NAVY,
                fg="#FFFFFF" if active else "#C7D7E9",
                activebackground=ACCENT_DARK if active else NAVY_SOFT,
            )
        if name == "home":
            self._refresh_home()
        elif name == "library":
            self._refresh_library()
        elif name == "review":
            self._enter_review()
        elif name == "add" and focus_entry:
            self.word_entry.focus_set()

    def _refresh_all(self) -> None:
        self._sync_current_card()
        self._refresh_home()
        self._refresh_library()
        cards = self.library.all_cards()
        self.db_info_var.set(f"词库：{self.library.path.name} · {len(cards)} 张")
        self._refresh_review_controls()

    def _sync_current_card(self) -> None:
        if self.current_card is None:
            return
        fresh = self.library.find(self.current_card["word"])
        self.current_card = fresh

    def _refresh_home(self) -> None:
        cards = self.library.all_cards()
        mastered = sum(1 for card in cards if card["mastered"])
        self.total_var.set(str(len(cards)))
        self.mastered_var.set(str(mastered))
        self.due_var.set(str(len(cards) - mastered))
        self.recent_tree.delete(*self.recent_tree.get_children())
        if not cards:
            self.recent_tree.pack_forget()
            self.recent_empty_label.pack(fill="both", expand=True)
            return
        self.recent_empty_label.pack_forget()
        self.recent_tree.pack(side="left", fill="both", expand=True)
        for card in reversed(cards[-5:]):
            meaning = card["meaning"]
            if len(meaning) > 34:
                meaning = meaning[:33] + "…"
            status = "已掌握" if card["mastered"] else "待背诵"
            self.recent_tree.insert(
                "",
                "end",
                values=(card["word"], meaning, status),
                tags=(("mastered" if card["mastered"] else "due"),),
            )

    def _refresh_library(self) -> None:
        cards = self.library.all_cards()
        filtered = filter_cards(cards, self.search_var.get(), self.filter_var.get())
        self.library_tree.delete(*self.library_tree.get_children())
        for card in filtered:
            status = "已掌握" if card["mastered"] else "待背诵"
            self.library_tree.insert(
                "",
                "end",
                values=(card["word"], card["phonetic"], card["meaning"], status),
                tags=(("mastered" if card["mastered"] else "due"),),
            )
        total = len(cards)
        mastered = sum(1 for card in cards if card["mastered"])
        self.library_count_var.set(
            f"显示 {len(filtered)} / 共 {total} 张 · 待背诵 {total - mastered}"
        )
        if filtered:
            self.library_empty_label.place_forget()
        else:
            self.library_empty_label.configure(
                text="没有符合条件的单词" if cards else "词库为空，请先添加单词"
            )
            self.library_empty_label.place(relx=0.5, rely=0.5, anchor="center")

    # ------------------------------------------------------------------ 添加与导入

    def _set_add_hint(self, text: str, *, error: bool = False) -> None:
        self.add_hint_var.set(text)
        self.add_hint_label.configure(fg=DANGER if error else MUTED)

    def _clear_add_hint(self) -> None:
        self._set_add_hint("输入一个英文单词，例如 apple；重复词不会再次添加。")

    def _add_word(self) -> None:
        if self.busy:
            return
        raw = self.word_var.get()
        if not raw.strip():
            self._set_add_hint("输入不能为空，请输入一个英文单词。", error=True)
            self.word_entry.focus_set()
            return
        word = normalize_english_word(raw)
        if word is None:
            self._set_add_hint(
                "只能录入单个英文单词（可含词内连字符或撇号），短语、中文和数字不支持。",
                error=True,
            )
            return
        existing = self.library.find(word)
        if existing is not None:
            self._display_result(existing)
            self._set_add_hint(f"单词“{word}”已经在词库中，没有重复添加。", error=False)
            self.status_var.set(f"重复单词：{word}")
            return
        self._clear_add_hint()
        self._set_add_hint(f"正在请求本地模型生成“{word}”的单词卡，请稍候……")
        self._start_task(
            f"正在生成 {word}，首次加载模型可能较慢……",
            lambda: self.client.generate_card(word),
            lambda details, target=word: self._finish_add(target, details),
            "生成失败",
        )

    def _finish_add(self, word: str, details: dict[str, str]) -> None:
        try:
            card = self.library.add_card(word, details)
        except DuplicateWordError:
            existing = self.library.find(word)
            if existing:
                self._display_result(existing)
            self._set_add_hint(f"单词“{word}”已经在词库中。")
            return
        except StorageError as exc:
            self._show_error("保存失败", exc)
            return
        self._display_result(card)
        self.word_var.set("")
        self._set_add_hint(f"“{word}”已添加并保存到词库。")
        self.status_var.set(f"已添加单词卡：{word}")
        self._refresh_all()
        if self.current_page == "add":
            self.word_entry.focus_set()

    def _display_result(self, card: dict[str, Any]) -> None:
        self.result_word_var.set(card["word"])
        self.result_phonetic_var.set(card["phonetic"])
        self.result_meaning_var.set(card["meaning"])
        self.result_example_var.set(card["example"])
        self.result_tip_var.set(card["tip"])

    def _choose_import(self) -> None:
        if self.busy:
            return
        path = filedialog.askopenfilename(
            title="选择单词清单",
            filetypes=[("TXT 单词清单", "*.txt"), ("所有文件", "*.*")],
            parent=self.root,
        )
        if path:
            self._start_import(path)

    def _start_import(self, path: str) -> None:
        try:
            plan = read_import_plan(path)
        except ImportFileError as exc:
            self._set_add_hint(str(exc), error=True)
            messagebox.showwarning("无法导入", str(exc), parent=self.root)
            return
        if not plan.entries:
            message = f"清单里没有可导入的英文单词，跳过 {len(plan.invalid_lines)} 行无效内容。"
            self._set_add_hint(message, error=True)
            messagebox.showwarning("无法导入", message, parent=self.root)
            return
        preview = (
            f"文件：{plan.path.name}\n"
            f"有效单词 {len(plan.entries)} 行，空行 {plan.blank_lines} 行，"
            f"无效内容 {len(plan.invalid_lines)} 行。\n\n"
            "重复单词会自动跳过。现在开始调用本地模型生成，是否继续？"
        )
        if not messagebox.askyesno("确认导入", preview, parent=self.root):
            return
        self._show_page("add")
        self._clear_add_hint()
        self._start_task(
            f"正在导入 {plan.path.name} …",
            lambda: self._process_import(plan),
            lambda report: self._finish_import(plan, report),
            "导入失败",
        )

    def _process_import(self, plan: ImportPlan) -> dict[str, Any]:
        success = 0
        duplicates = 0
        format_failures = 0
        unprocessed = 0
        aborted = ""
        total = len(plan.entries)
        for position, entry in enumerate(plan.entries, start=1):
            self._post_progress(f"正在导入 {position}/{total}：{entry.word}")
            if self.library.find(entry.word) is not None:
                duplicates += 1
                continue
            try:
                details = self.client.generate_card(entry.word)
            except LLMResponseError:
                format_failures += 1
                continue
            except (LLMServiceError, LLMTimeoutError) as exc:
                aborted = str(exc)
                unprocessed = total - position
                break
            try:
                self.library.add_card(entry.word, details)
            except DuplicateWordError:
                duplicates += 1
            except StorageError as exc:
                aborted = str(exc)
                unprocessed = total - position
                break
            else:
                success += 1
        return {
            "success": success,
            "duplicates": duplicates,
            "invalid": len(plan.invalid_lines),
            "format_failures": format_failures,
            "blank_lines": plan.blank_lines,
            "unprocessed": unprocessed,
            "aborted": aborted,
        }

    def _finish_import(self, plan: ImportPlan, report: dict[str, Any]) -> None:
        self._refresh_all()
        summary = summarize_results(
            success=report["success"],
            duplicates=report["duplicates"],
            invalid=report["invalid"],
            format_failures=report["format_failures"],
            blank_lines=report["blank_lines"],
            unprocessed=report["unprocessed"],
        )
        lines = [f"文件：{plan.path.name}", summary]
        if plan.invalid_lines:
            preview = "；".join(
                f"第 {line} 行 {text}" for line, text in plan.invalid_lines[:3]
            )
            lines.append(f"无效行：{preview}")
        if report["aborted"]:
            lines += ["", f"导入中止：{report['aborted']}"]
        self.status_var.set("导入结束：" + summary)
        if report["success"]:
            self._refresh_all()
            self._show_page("library")
        message = "\n".join(lines)
        if report["aborted"]:
            messagebox.showwarning("导入中止", message, parent=self.root)
        else:
            messagebox.showinfo("导入结束", message, parent=self.root)

    # ------------------------------------------------------------------ 背诵

    def _enter_review(self) -> None:
        if self.current_card is not None:
            fresh = self.library.find(self.current_card["word"])
            if fresh is not None and not fresh["mastered"]:
                self.current_card = fresh
                self._render_review()
                return
        self.current_card = None
        self.revealed = False
        self._draw_review(exclude_current=False)

    def _draw_review(self, *, exclude_current: bool) -> None:
        if self.busy:
            return
        due = self.library.due_cards()
        if not due:
            self._show_review_empty()
            return
        current_word = None
        if exclude_current and self.current_card is not None:
            current_word = self.current_card["word"]
        card = pick_review_card(due, current_word, self.rng)
        if card is None:
            self._show_review_empty()
            return
        self.current_card = dict(card)
        self.revealed = False
        self._render_review()
        self.status_var.set(f"抽到：{card['word']}")

    def _render_review(self) -> None:
        card = self.current_card
        if card is None:
            self._show_review_empty()
            return
        self.front_word_var.set(card["word"])
        self.front_word_label.configure(
            font=(self.font_family, 48 if len(card["word"]) <= 12 else 34, "bold")
        )
        self.back_word_var.set(card["word"])
        self.back_phonetic_var.set(card["phonetic"])
        self.back_meaning_var.set(card["meaning"])
        self.back_example_var.set(card["example"])
        self.back_tip_var.set(card["tip"])
        if self.revealed:
            self.back_frame.tkraise()
            self.review_message_var.set("核对背面后，可以选择“标记已掌握”或“换一张”。")
        else:
            self.front_frame.tkraise()
            self.review_message_var.set("先回忆它的音标、释义和用法，再点击“显示答案”。")
        self._refresh_review_controls()

    def _show_review_empty(self) -> None:
        self.current_card = None
        self.revealed = False
        if not self.library.all_cards():
            self.empty_title_var.set("词库还是空的")
            self.empty_subtitle_var.set("先到“添加单词”生成一张卡片，再回来开始背诵。")
            self.review_message_var.set("暂无待背诵内容。")
        else:
            self.empty_title_var.set("全部单词都已掌握")
            self.empty_subtitle_var.set("可以继续添加新单词，或点击“清空掌握标记”重新背诵。")
            self.review_message_var.set("本轮已经全部掌握。")
        self.empty_frame.tkraise()
        self._refresh_review_controls()

    def _toggle_answer(self) -> None:
        if self.current_card is None or self.busy:
            return
        self.revealed = not self.revealed
        if self.revealed:
            self.back_frame.tkraise()
            self.review_message_var.set("核对背面后，可以选择“标记已掌握”或“换一张”。")
        else:
            self.front_frame.tkraise()
            self.review_message_var.set("先回忆它的音标、释义和用法，再点击“显示答案”。")
        self._refresh_review_controls()

    def _mark_current_mastered(self) -> None:
        card = self.current_card
        if card is None or self.busy or card["mastered"]:
            return
        try:
            changed = self.library.mark_mastered(card["word"])
        except (StorageError, WordNotFoundError) as exc:
            self._show_error("保存掌握标记失败", exc)
            return
        self.current_card["mastered"] = True
        self._refresh_all()
        if changed:
            due_count = len(self.library.due_cards())
            if due_count:
                self.review_message_var.set(
                    f"“{card['word']}”已标记为已掌握。还有 {due_count} 张待背诵，可以点击“换一张”。"
                )
                self.status_var.set(f"已掌握：{card['word']}")
            else:
                self.review_message_var.set("全部单词都已掌握，本轮完成。可清空掌握标记重新开始。")
                self.status_var.set("全部单词已掌握")
        self._refresh_review_controls()

    def _reset_mastered(self) -> None:
        if self.busy:
            return
        mastered = sum(1 for card in self.library.all_cards() if card["mastered"])
        if not mastered:
            self.status_var.set("当前没有掌握标记")
            self.review_message_var.set("当前没有需要清除的掌握标记。")
            return
        if not messagebox.askyesno(
            "清空掌握标记",
            f"将把 {mastered} 张卡片的“已掌握”标记清空，单词卡片本身不会删除。是否继续？",
            parent=self.root,
        ):
            return
        try:
            count = self.library.reset_mastered()
        except StorageError as exc:
            self._show_error("重置掌握标记失败", exc)
            return
        self.current_card = None
        self.revealed = False
        self._refresh_all()
        self._draw_review(exclude_current=False)
        self.status_var.set(f"已清除 {count} 个掌握标记并保存")

    def _refresh_review_controls(self) -> None:
        if not hasattr(self, "reveal_button") or self.busy:
            return
        card = self.current_card
        all_cards = self.library.all_cards()
        due = [item for item in all_cards if not item["mastered"]]
        mastered_count = len(all_cards) - len(due)
        has_card = card is not None

        self.reveal_button.configure(
            text="隐藏答案" if self.revealed else "显示答案",
            state="normal" if has_card else "disabled",
        )
        if has_card and card["mastered"]:
            self.know_button.configure(text="已掌握", state="disabled")
        else:
            self.know_button.configure(
                text="标记已掌握",
                state="normal" if has_card else "disabled",
            )
        self.next_button.configure(state="normal" if due else "disabled")
        self.reset_button.configure(state="normal" if mastered_count else "disabled")

    # ------------------------------------------------------------------ 退出

    def _on_close(self) -> None:
        if self.busy:
            if not messagebox.askyesno(
                "任务仍在进行",
                "模型请求或导入尚未完成。确定退出吗？已保存的卡片会保留。",
                parent=self.root,
            ):
                return
            # 后台线程可能正在写词库；已完成的卡片均已原子保存，避免并发再保存一次。
            self.closing = True
            self.root.destroy()
            return
        try:
            self.library.save()
        except StorageError as exc:
            self._show_error("退出前保存失败", exc)
            return
        self.closing = True
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except tk.TclError:
                pass
        self.root.destroy()


def main() -> int:
    try:
        settings = Settings.from_env()
        client = OllamaClient(settings.base_url, settings.model, settings.timeout)
        library = WordLibrary.load(settings.data_file)
    except (ConfigError, StorageError, ValueError) as exc:
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("无法启动程序", str(exc), parent=root)
            root.destroy()
        except tk.TclError:
            print(f"无法启动程序：{exc}", file=sys.stderr)
        return 1

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"无法打开图形窗口：{exc}", file=sys.stderr)
        print("请确认当前系统支持 Tkinter 桌面显示，或继续使用 python main.py。", file=sys.stderr)
        return 1
    WordCardDesktop(root, settings, client, library)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
