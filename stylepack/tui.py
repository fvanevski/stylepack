import os
import subprocess
import json
from pathlib import Path
import httpx

from textual import work, on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import (
    Header, Footer, Button, Input, Label, Select, Checkbox, 
    TabbedContent, TabPane, Log, TextArea, Collapsible, SelectionList
)

from stylepack.io import iter_input_files, normalize_text
from stylepack.text import narrative_chunks
from stylepack.config import ChunkingConfig

CONFIG_PATH = Path("~/.stylepack_tui.json").expanduser()

def load_tui_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}

def save_tui_config(data: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(data), encoding="utf-8")


class StylepackTUI(App):
    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("f1", "tab_compile", "Compile Tab"),
        ("f2", "tab_prompt", "Prompt Tab"),
        ("f3", "tab_gen", "Generate Tab"),
        ("escape", "unfocus", "Unfocus/Back"),
    ]

    CSS = """
    Screen {
        background: $surface;
    }
    TabPane {
        padding: 1;
    }
    Input, Select, TextArea {
        margin-bottom: 1;
    }
    .form-row {
        height: auto;
        margin-bottom: 1;
    }
    .label {
        width: 30;
        padding-top: 1;
    }
    .label-short {
        width: 11;
        padding-top: 1;
    }
    .input-short {
        width: 15;
    }
    .input-num {
        width: 14;
    }
    .btn-row {
        height: auto;
        margin-top: 1;
        align: right middle;
    }
    Log {
        height: 1fr;
        border: solid $primary;
        margin-top: 1;
    }
    #lbl_est_chunks {
        margin-left: 31;
        color: $text-muted;
        margin-bottom: 1;
    }
    """

    def compose(self) -> ComposeResult:
        cfg = load_tui_config()
        default_root = cfg.get("global_root_dir", str(Path("stylepacks").resolve()))
        yield Header()
        yield Horizontal(Label("Root Stylepack Dir:", classes="label"), Input(id="global_root_dir", value=default_root, placeholder="e.g. /home/user/stylepacks"), classes="form-row")
        
        with TabbedContent(initial="tab-compile"):
            # Tab 1: Compile Stylepack
            with TabPane("1. Compile Stylepack", id="tab-compile"):
                yield VerticalScroll(
                    Horizontal(Label("Corpus Path:", classes="label"), Input(id="c_path", placeholder="e.g. /tmp/samples"), classes="form-row"),
                    Label("Estimated Available Chunks: (type a path...)", id="lbl_est_chunks"),
                    Horizontal(Label("Profile Name:", classes="label"), Input(id="c_name", placeholder="e.g. alice"), classes="form-row"),
                    Horizontal(Label("Max Chunks to Sample:", classes="label"), Input(id="c_chunks", placeholder="e.g. 50 or 25% (leave blank for all)"), classes="form-row"),
                    Horizontal(Label("Enable LLM Analysis:", classes="label"), Checkbox(id="c_analyze", value=True), classes="form-row"),
                    Horizontal(Label("Max Analysis Chunks:", classes="label"), Input(id="c_analysis_chunks", placeholder="e.g. 10 or 10% (leave blank for all)"), classes="form-row"),
                    Horizontal(
                        Label("Temp:", classes="label-short"), Input(id="c_temp", value="0.2", classes="input-num"),
                        Label("Reasoning:", classes="label-short"), Select([("default", "default"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh")], id="c_reasoning", value="low", classes="input-short"),
                        classes="form-row"
                    ),
                    Horizontal(
                        Label("Top-P:", classes="label-short"), Input(id="c_top_p", value="1.0", classes="input-num"),
                        Label("Top-K:", classes="label-short"), Input(id="c_top_k", value="-1", classes="input-num"),
                        Label("Min-P:", classes="label-short"), Input(id="c_min_p", value="0.0", classes="input-num"),
                        Label("Rep-Pen:", classes="label-short"), Input(id="c_rep_pen", value="1.0", classes="input-num"),
                        classes="form-row"
                    ),
                    Horizontal(
                        Button("Run Compilation", id="btn_compile", variant="primary"),
                        classes="btn-row"
                    ),
                    Log(id="log_compile")
                )
            
            # Tab 2: Generate Prompt
            with TabPane("2. Generate Prompt", id="tab-prompt"):
                yield VerticalScroll(
                    Horizontal(Label("Select Stylepack:", classes="label"), Select([], id="p_profile_select", prompt="Select a stylepack..."), classes="form-row"),
                    Horizontal(Label("Scene Title:", classes="label"), Input(id="p_title", placeholder="Alice meets the Owl"), classes="form-row"),
                    Horizontal(Label("Scene Objective:", classes="label"), TextArea(id="p_objective", text=""), classes="form-row"),
                    Horizontal(Label("POV:", classes="label"), Select([
                        ("first-person", "first-person"),
                        ("second-person", "second-person"),
                        ("third-person-limited", "third-person-limited"),
                        ("third-person-omniscient", "third-person-omniscient"),
                        ("third-person-objective", "third-person-objective"),
                        ("first-person-peripheral", "first-person-peripheral")
                    ], id="p_pov", prompt="Select POV..."), classes="form-row"),
                    Horizontal(Label("Tones (Custom):", classes="label"), Input(id="p_tones", placeholder="e.g. whimsical, absurd"), classes="form-row"),
                    Collapsible(SelectionList(id="p_tones_list"), title="Suggested Tones from Stylepack", id="p_tones_collapsible", collapsed=True),
                    Horizontal(Label("Prompt Depth:", classes="label"), Select([("compact", "compact"), ("standard", "standard"), ("deep", "deep")], id="p_depth", value="standard"), classes="form-row"),
                    Horizontal(
                        Button("Generate Prompt Packet", id="btn_prompt", variant="primary"),
                        classes="btn-row"
                    ),
                    Log(id="log_prompt")
                )

            # Tab 3: Scene Generation
            with TabPane("3. Scene Generation", id="tab-gen"):
                yield VerticalScroll(
                    Horizontal(Label("Prompt File:", classes="label"), Input(id="g_prompt_file", value="rendered_prompt.txt"), classes="form-row"),
                    Horizontal(Label("Target Content Tokens:", classes="label"), Input(id="g_tokens", value="4000"), classes="form-row"),
                    Horizontal(
                        Label("Temp:", classes="label-short"), Input(id="g_temp", value="0.7", classes="input-num"),
                        Label("Reasoning:", classes="label-short"), Select([("default", "default"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh")], id="g_reasoning", value="low", classes="input-short"),
                        classes="form-row"
                    ),
                    Horizontal(
                        Label("Top-P:", classes="label-short"), Input(id="g_top_p", value="1.0", classes="input-num"),
                        Label("Top-K:", classes="label-short"), Input(id="g_top_k", value="-1", classes="input-num"),
                        Label("Min-P:", classes="label-short"), Input(id="g_min_p", value="0.0", classes="input-num"),
                        Label("Rep-Pen:", classes="label-short"), Input(id="g_rep_pen", value="1.0", classes="input-num"),
                        classes="form-row"
                    ),
                    Horizontal(
                        Button("Run Local LLM Generation", id="btn_generate", variant="primary"),
                        classes="btn-row"
                    ),
                    Log(id="log_gen")
                )
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn_compile":
            event.button.disabled = True
            event.button.label = "Running Compilation..."
            self.run_compile(event.button)
        elif event.button.id == "btn_prompt":
            event.button.disabled = True
            event.button.label = "Generating Prompt..."
            self.run_prompt(event.button)
        elif event.button.id == "btn_generate":
            event.button.disabled = True
            event.button.label = "Generating Scene..."
            self.run_generate(event.button)

    def action_tab_compile(self) -> None:
        self.query_one(TabbedContent).active = "tab-compile"

    def action_tab_prompt(self) -> None:
        self.query_one(TabbedContent).active = "tab-prompt"

    def action_tab_gen(self) -> None:
        self.query_one(TabbedContent).active = "tab-gen"

    def action_unfocus(self) -> None:
        self.set_focus(None)

    @on(Input.Changed, "#c_path")
    def update_estimation(self, event: Input.Changed) -> None:
        self.run_estimation(event.value)

    @work(exclusive=True, thread=True)
    def run_estimation(self, path_str: str) -> None:
        lbl = self.query_one("#lbl_est_chunks", Label)
        if not path_str:
            self.call_from_thread(lbl.update, "Estimated Available Chunks: 0")
            return
        try:
            p = Path(path_str).expanduser()
            if not p.exists():
                self.call_from_thread(lbl.update, "Estimated Available Chunks: Path not found")
                return
        except RuntimeError:
            self.call_from_thread(lbl.update, "Estimated Available Chunks: Invalid path")
            return
            
        self.call_from_thread(lbl.update, "Estimated Available Chunks: Scanning...")
        
        try:
            extensions = {".txt", ".md", ".markdown"}
            files = list(iter_input_files([p], extensions))
            total_chunks = 0
            cfg = ChunkingConfig()
            for f in files:
                raw = f.read_text(encoding="utf-8")
                text = normalize_text(raw)
                segments = narrative_chunks(
                    text,
                    min_words=cfg.min_words,
                    target_words=cfg.target_words,
                    max_words=cfg.max_words,
                    preserve_headings=cfg.preserve_headings,
                )
                total_chunks += len([s for s in segments if s.text.strip()])
            
            self.call_from_thread(lbl.update, f"Estimated Available Chunks: {total_chunks}")
        except Exception as e:
            self.call_from_thread(lbl.update, f"Estimated Available Chunks: Error - {e}")

    def on_mount(self) -> None:
        self.update_stylepack_list(self.query_one("#global_root_dir", Input).value)

    @on(Input.Changed, "#global_root_dir")
    def on_root_dir_changed(self, event: Input.Changed) -> None:
        self.update_stylepack_list(event.value)
        cfg = load_tui_config()
        cfg["global_root_dir"] = event.value
        save_tui_config(cfg)

    def update_stylepack_list(self, root_str: str) -> None:
        sel = self.query_one("#p_profile_select", Select)
        if not root_str:
            sel.set_options([])
            return
        try:
            root = Path(root_str).expanduser()
        except RuntimeError:
            sel.set_options([])
            return
            
        options = []
        if root.exists() and root.is_dir():
            for d in root.iterdir():
                if d.is_dir() and (d / "manifest.json").exists():
                    options.append((d.name, str(d)))
                    
        sel.set_options(options)

    @on(Select.Changed, "#p_profile_select")
    def on_profile_changed(self, event: Select.Changed) -> None:
        if not event.value or event.value == Select.BLANK:
            return
        
        prof_path = Path(str(event.value)) / "style-profile.json"
        if not prof_path.exists():
            return
            
        try:
            data = json.loads(prof_path.read_text(encoding="utf-8"))
            traits = data.get("dominant_traits", {})
            
            # Default POV
            povs = traits.get("pov", [])
            if povs and povs[0].get("value"):
                norm_pov = povs[0]["value"].replace(" ", "-")
                self.query_one("#p_pov", Select).value = norm_pov
                
            # Default Tones
            tones = traits.get("tones", [])
            sel_list = self.query_one("#p_tones_list", SelectionList)
            sel_list.clear_options()
            
            # Populate up to 10 top tones
            for t in tones[:10]:
                val = t.get("value")
                if val:
                    # Add as unchecked
                    sel_list.add_option((val, val, False))
        except Exception:
            pass

    @work(exclusive=True, thread=True)
    def run_compile(self, btn: Button) -> None:
        try:
            log = self.query_one("#log_compile", Log)
            self.call_from_thread(log.clear)
            root_dir = self.query_one("#global_root_dir", Input).value or "stylepacks"
            path = self.query_one("#c_path", Input).value
            name = self.query_one("#c_name", Input).value
            chunks = self.query_one("#c_chunks", Input).value
            analysis_chunks = self.query_one("#c_analysis_chunks", Input).value
            analyze = self.query_one("#c_analyze", Checkbox).value
            c_temp = self.query_one("#c_temp", Input).value
            c_reason = self.query_one("#c_reasoning", Select).value
            c_top_p = self.query_one("#c_top_p", Input).value
            c_top_k = self.query_one("#c_top_k", Input).value
            c_min_p = self.query_one("#c_min_p", Input).value
            c_rep_pen = self.query_one("#c_rep_pen", Input).value

            if not path or not name:
                self.call_from_thread(log.write_line, "Error: Corpus Path and Profile Name required.")
                return

            output_dir = Path(root_dir).expanduser() / name
            cmd = ["stylepack", "compile", "-n", name, path, "-o", str(output_dir)]
            if not analyze:
                cmd.append("--no-analysis")

            env = os.environ.copy()
            if chunks.strip():
                env["STYLEPACK_CHUNKING__MAX_CHUNKS"] = chunks.strip()
            if analysis_chunks.strip():
                env["STYLEPACK_ANALYSIS__MAX_ANALYSIS_CHUNKS"] = analysis_chunks.strip()
            if c_temp.strip():
                env["STYLEPACK_ANALYSIS__TEMPERATURE"] = c_temp.strip()
            if c_reason and c_reason != Select.BLANK and c_reason != "default":
                env["STYLEPACK_ANALYSIS__REASONING_EFFORT"] = c_reason
            if c_top_p.strip():
                env["STYLEPACK_ANALYSIS__TOP_P"] = c_top_p.strip()
            if c_top_k.strip():
                env["STYLEPACK_ANALYSIS__TOP_K"] = c_top_k.strip()
            if c_min_p.strip():
                env["STYLEPACK_ANALYSIS__MIN_P"] = c_min_p.strip()
            if c_rep_pen.strip():
                env["STYLEPACK_ANALYSIS__REPETITION_PENALTY"] = c_rep_pen.strip()

            self.call_from_thread(log.write_line, f"Running: {' '.join(cmd)}")
            
            try:
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
                for line in process.stdout:
                    self.call_from_thread(log.write_line, line.strip())
                process.wait()
                self.call_from_thread(log.write_line, f"Done! Exit code: {process.returncode}")
                # Rescan available stylepacks when complete
                self.call_from_thread(self.update_stylepack_list, root_dir)
            except Exception as e:
                self.call_from_thread(log.write_line, f"Exception: {e}")
        finally:
            def _reset():
                btn.disabled = False
                btn.label = "Run Compilation"
            self.call_from_thread(_reset)

    @work(exclusive=True, thread=True)
    def run_prompt(self, btn: Button) -> None:
        try:
            log = self.query_one("#log_prompt", Log)
            self.call_from_thread(log.clear)
            p_dir = self.query_one("#p_profile_select", Select).value
            title = self.query_one("#p_title", Input).value
            obj = self.query_one("#p_objective", TextArea).text
            pov = self.query_one("#p_pov", Select).value
            tones_input = self.query_one("#p_tones", Input).value
            tones_checked = self.query_one("#p_tones_list", SelectionList).selected
            depth = self.query_one("#p_depth", Select).value

            if p_dir == Select.BLANK or not title.strip() or not obj.strip():
                self.call_from_thread(log.write_line, "Error: You must select a stylepack, and provide a title and objective.")
                return

            if pov == Select.BLANK:
                pov = ""

            all_tones = [t.strip() for t in tones_input.split(",") if t.strip()]
            for t in tones_checked:
                if t not in all_tones:
                    all_tones.append(t)

            p_dir_path = Path(str(p_dir))
            
            import yaml
            scene_path = p_dir_path / "tui_scene.yaml"
            scene_data = {
                "title": title,
                "narrative_objective": obj,
                "pov": str(pov),
                "tones": all_tones
            }
            scene_path.write_text(yaml.safe_dump(scene_data), encoding="utf-8")
            self.call_from_thread(log.write_line, f"Created {scene_path}")

            out_path = p_dir_path / f"rendered_prompt_{depth}.txt"
            cmd = ["stylepack", "prompt", str(p_dir), str(scene_path), "-o", str(out_path)]
            if depth:
                cmd.extend(["--depth", depth])
                
            self.call_from_thread(log.write_line, f"Running: {' '.join(cmd)}")

            try:
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in process.stdout:
                    self.call_from_thread(log.write_line, line.strip())
                process.wait()
                self.call_from_thread(log.write_line, f"Done! Exit code: {process.returncode}. Prompt saved to {out_path}")
                
                if process.returncode == 0:
                    def _update_gen():
                        self.query_one("#g_prompt_file", Input).value = str(out_path)
                    self.call_from_thread(_update_gen)
            except Exception as e:
                self.call_from_thread(log.write_line, f"Exception: {e}")
        finally:
            def _reset():
                btn.disabled = False
                btn.label = "Generate Prompt Packet"
            self.call_from_thread(_reset)

    @work(exclusive=True, thread=True)
    def run_generate(self, btn: Button) -> None:
        try:
            log = self.query_one("#log_gen", Log)
            self.call_from_thread(log.clear)
            
            prompt_file = self.query_one("#g_prompt_file", Input).value
            target_tokens = int(self.query_one("#g_tokens", Input).value or "4000")
            api_max_tokens = target_tokens + 12000  # Padded limit for reasoning overhead
            
            temp_str = self.query_one("#g_temp", Input).value
            reasoning = self.query_one("#g_reasoning", Select).value
            top_p_str = self.query_one("#g_top_p", Input).value
            top_k_str = self.query_one("#g_top_k", Input).value
            min_p_str = self.query_one("#g_min_p", Input).value
            rep_pen_str = self.query_one("#g_rep_pen", Input).value

            if not Path(prompt_file).exists():
                self.call_from_thread(log.write_line, f"Error: Prompt file {prompt_file} not found.")
                return

            prompt_text = Path(prompt_file).read_text(encoding="utf-8")
            
            target_words = int(target_tokens * 0.75)
            instruction = (
                f"You are a creative writer mimicking the style specified in the prompt packet.\n"
                f"CRITICAL REQUIREMENT: Your final visible output must be approximately {target_tokens} tokens (or roughly {target_words} words) long.\n"
                f"Use your reasoning process to carefully plan your pacing, structure, and word count to meet this exact length requirement before outputting the final story.\n\n"
                f"{prompt_text}"
            )
            
            payload = {
                "model": "chat",
                "messages": [
                    {"role": "user", "content": instruction}
                ],
                "max_tokens": api_max_tokens,
            }

            if temp_str.strip():
                payload["temperature"] = float(temp_str.strip())
            if reasoning and reasoning != Select.BLANK and reasoning != "default":
                payload["reasoning_effort"] = reasoning
            if top_p_str.strip():
                payload["top_p"] = float(top_p_str.strip())
            if top_k_str.strip():
                payload["top_k"] = int(top_k_str.strip())
            if min_p_str.strip():
                payload["min_p"] = float(min_p_str.strip())
            if rep_pen_str.strip():
                payload["repetition_penalty"] = float(rep_pen_str.strip())

            self.call_from_thread(log.write_line, f"Calling Local LLM at 127.0.0.1:8002/v1 with target_tokens={target_tokens} (API max_tokens={api_max_tokens}), reasoning={payload.get('reasoning_effort', 'default')}...")
            
            try:
                response = httpx.post(
                    "http://127.0.0.1:8002/v1/chat/completions",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=300.0
                )
                
                if response.status_code == 200:
                    data = response.json()
                    msg = data["choices"][0]["message"]
                    reasoning = msg.get("reasoning", "") or ""
                    content = msg.get("content", "") or ""
                    
                    output = f"=== REASONING ===\n{reasoning}\n=== CONTENT ===\n{content}"
                    output_file = Path(prompt_file).parent / "tui_generated_scene.txt"
                    output_file.write_text(output, encoding="utf-8")
                    self.call_from_thread(log.write_line, f"Success! Output saved to {output_file}")
                    self.call_from_thread(log.write_line, output[:500] + "...\n[Truncated]")
                else:
                    self.call_from_thread(log.write_line, f"HTTP Error {response.status_code}: {response.text}")
            except Exception as e:
                self.call_from_thread(log.write_line, f"Exception: {e}")
        finally:
            def _reset():
                btn.disabled = False
                btn.label = "Run Local LLM Generation"
            self.call_from_thread(_reset)

def run_tui() -> None:
    app = StylepackTUI()
    app.run()

if __name__ == "__main__":
    run_tui()
