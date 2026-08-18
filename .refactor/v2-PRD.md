# Stylepack V2: Continual Scene Generation

## Goal Description
The objective for Stylepack v2 is to build a **Continual Scene Generation Mode**. While v1 focused on single-shot, standalone scene generation, v2 will allow writers to chain scenes together into a continuous narrative. This mode will seamlessly carry over context ("continuity") from previously generated scenes while exposing granular, per-scene control knobs (such as dynamic shifting of POV, tone, and pacing) to steer the generative direction of the next beat. 

## Context Management Strategy
> [!TIP]
> **Intelligent Beat-Based Context Injection:** We will not feed raw generative chunks into subsequent scenes (which invites stylistic repetition and hallucination), nor will we use highly abstracted generic summaries. 
> Instead, a secondary LLM pipeline will process the raw output of each generated scene and transform it into a **Structured Beat Hierarchy**. This hierarchical payload will capture relevant driving story mechanics:
> - **Plot Advancements:** What materially changed in the scene?
> - **Character State Deltas:** Shifts in relationships, knowledge, or emotional state.
> - **Unresolved Tension:** Hooks and constraints that must propel the next scene.
>
> This strictly formatted data payload will dynamically populate the **Scene Objective** parameters of the subsequent prompt packet. This ensures the model receives highly precise architectural bounds for its next interpretive generation without mirroring previous prose.
>
> **Dual-Corpus Style Augmentation & Anti-Contagion Filter:**
> The continual mode will not only carry over narrative beats but will also intelligently evolve the stylistic rendering through a dual-corpus architecture:
> 1. **Primary Stylepack Corpus:** The static base style constraints originally compiled.
> 2. **Secondary Story-Specific Corpus:** A dynamic, living corpus built specifically for this continuous story thread. As each scene is generated, it is automatically analyzed and digested into this secondary corpus.
> 
> *Crucially*, the digestion process into the Secondary Corpus is modulated by a rigorous anti-contagion filter. The system will comparatively analyze the new scene against both the Primary and growing Secondary corpora. Any highly duplicative generated content, repetitive phrasing loops, or redundant mechanics are aggressively filtered out or modulated. This prevents the "echo chamber" effect where a model recursively copies its own generative tics, thereby keeping the context window pristine and preventing subsequent scenes from muddying or hallucinating.

## Architectural Decisions
> [!NOTE]
> Based on our design review, the following core decisions have been finalized for v2:
> 1. **UI Layout:** Continual mode will be implemented as a new **Tab 4** to isolate it from single-shot generation. It may be migrated to a dedicated standalone TUI in the future.
> 2. **Editable Continuity:** The system will expose a **"Continuity Track"** UI pane. Writers will have full transparency to inspect and manually tweak the LLM-extracted Beat Hierarchy before locking it in for the next scene's prompt.
> 3. **Corpus Persistence:** The Secondary Story-Specific Corpus will be persistently written to disk alongside the story text (e.g., in a dedicated subfolder within the chosen primary stylepack). This ensures massive multi-session stories can be resumed days later with their evolved style intact.
> 4. **Anti-Contagion Logic:** The deduplication/anti-contagion thresholds will be mathematically hardcoded in the backend to ensure immediate out-of-the-box efficacy without burdening the UI with additional sliders. Fine-grained exposure can be added in a later version.

---

## Proposed Changes

### TUI Architecture (Tab 4: Continual Mode)
We will create a new dedicated tab for Continual Mode to prevent cluttering the single-shot generation UI.

#### [MODIFY] `stylepack/tui.py`
We will introduce a state-managed Continual Mode layout.
- **Story History Pane:** A read-only (or editable) `TextArea` that displays the aggregated story prose generated so far.
- **Continuity Track (Beat Hierarchy):** A pane displaying the extracted hierarchical plot/character/tension data derived from the last scene. The user can review or manually edit this data before it is locked in as the context injection for the next scene.
- **Next Scene Knobs:** A control panel mimicking Tab 2 & 3, but compact. It will include:
  - Scene Objective (`TextArea`)
  - POV (`Select`)
  - Tones (`Input` + `SelectionList`)
  - Target Content Tokens (`Input`)
  - LLM Knobs (Temp, Top-P, etc.)
- **Action Buttons:** 
  - `Generate Next Scene`: Takes the current Story History, writes it to `continuity.txt`, compiles the new prompt packet, calls the LLM, and appends the result to the Story History.
  - `Undo Last Scene`: Removes the last generated block in case the LLM went off track.
  - `Export Story`: Saves the aggregated text.

### Backend Pipeline Integration
The Stylepack runtime already supports a `--continuity` flag in the prompt builder, which reads from a text file and makes it available to the packet renderer.

#### [MODIFY] `stylepack/tui.py` (Action Handlers)
- `run_generate_next()`: 
  1. Pass the raw generative output of the prior scene to a specialized secondary LLM call prompted to extract the **Structured Beat Hierarchy**.
  2. Parse the LLM's response and automatically inject this structured context into the **Scene Objective** and `continuity_tmp.txt` for the next beat.
  3. **Dual-Corpus Digestion:** Feed the raw output of the prior scene into the `stylepack compile` pipeline directed at a temporary "Secondary Story Corpus".
  4. **Anti-Contagion Modulation:** Diff the newly extracted style chunks against the Primary Corpus and the existing Secondary Corpus. Discard or severely down-weight stylistic overlaps and repetitive semantic loops.
  5. Write the current scene's new directive knobs (POV, Tones, etc.) to `tui_scene_tmp.yaml`.
  6. Call `stylepack prompt ... --continuity continuity_tmp.txt` using a hybrid profile target that merges the Primary and Secondary corpora.
  7. Fire the Local API call to VLLM to generate the next interpretive scene.
  8. Append the newly generated prose to the main Story pane and repeat the cycle.

---

## Verification Plan

### Automated Tests
```bash
rtk pytest tests/test_runtime.py
```
(If applicable, testing the continuity injection logic in the prompt builder)

### Manual Verification
1. Launch `stylepack tui`.
2. Navigate to the new Continual Mode tab.
3. Select a stylepack and generate "Scene 1". Verify the text populates the history.
4. Change the Tone and POV, provide a new objective for "Scene 2".
5. Generate "Scene 2". Verify the API payload successfully receives the continuity from Scene 1, and the resulting text correctly continues the narrative while adopting the new Tone and POV.
