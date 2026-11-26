import os
from dotenv import load_dotenv
import gradio as gr

from core.agents import MultiAgentCADOrchestrator
from core.rag_indexer import CADRagIndexer

load_dotenv()

rag_indexer = CADRagIndexer()

MODEL_CHOICES = [
    "ollama/qwen2.5-coder:7b",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
]


def run_cad_pipeline(
    prompt: str,
    planner_model: str,
    coder_model: str,
    critic_model: str,
    force_full_pipeline: bool,
    auto_fallback_local: bool,
    api_key: str,
):
    if not prompt or not prompt.strip():
        return (
            None,
            None,
            "Please enter a parametric CAD description.",
            "",
            "No execution trace yet.",
            "",
        )

    try:
        orchestrator = MultiAgentCADOrchestrator(
            rag_indexer=rag_indexer,
            planner_model=planner_model,
            coder_model=coder_model,
            critic_model=critic_model,
            api_key=api_key,
            auto_fallback_local=auto_fallback_local,
        )
        state = orchestrator.run(
            user_prompt=prompt.strip(),
            force_full_pipeline=force_full_pipeline,
        )
    except Exception as exc:
        return (
            None,
            None,
            f"Pipeline Error: {exc}",
            "",
            f"Orchestrator aborted: {exc}",
            "",
        )

    trace_log = state.format_trace_log()
    if state.success:
        glb_path = state.ocp_result.get("glb_path")
        step_path = state.ocp_result.get("step_path")
        return (
            glb_path,
            step_path,
            state.final_status,
            state.current_code,
            trace_log,
            prompt.strip(),
        )

    return (
        None,
        None,
        state.final_status or "Generation failed OpenCASCADE B-Rep validation.",
        state.current_code,
        trace_log,
        "",
    )


def approve_and_save_to_rag(verified_prompt: str, verified_code: str) -> str:
    if not verified_prompt or not verified_code:
        return "Generate a validated CAD model first before saving to RAG."
    doc_id = rag_indexer.add_verified_part(verified_prompt, verified_code)
    return f"Saved verified part to ChromaDB RAG store (ID: {doc_id[:12]}...)."


def clear_workspace():
    return (
        "",    # prompt_input
        None,  # viewer_3d
        None,  # step_download
        "",    # status_box
        "",    # rag_feedback_box
        "",    # code_output
        "",    # trace_output
        "",    # verified_prompt_state
    )


with gr.Blocks(title="Text-to-CAD: Multi-Agent Parametric CAD Generator") as demo:
    gr.Markdown(
        "# Text-to-CAD: Adaptive Multi-Agent Parametric Generator\n"
        "Translates natural language descriptions into watertight B-Rep solids (`build123d` / OpenCASCADE) "
        "with deterministic validation, self-healing repair, and ChromaDB RAG memory."
    )

    verified_prompt_state = gr.State("")

    with gr.Row():
        with gr.Column(scale=5):
            prompt_input = gr.Textbox(
                label="Part Description",
                placeholder=(
                    "e.g., Create a flanged pipe collar with a 100mm diameter base flange (10mm thick), "
                    "a 45mm diameter central hub extending 35mm above the flange, a 32mm central through-bore, "
                    "and 6 bolt holes (8mm diameter) on a 75mm pitch circle."
                ),
                lines=4,
            )

            with gr.Accordion("Multi-Agent Routing & Model Settings", open=False):
                with gr.Row():
                    planner_model_dd = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value="ollama/qwen2.5-coder:7b",
                        label="Agent 1: CAD Planner Model",
                        allow_custom_value=True,
                    )
                    coder_model_dd = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value="ollama/qwen2.5-coder:7b",
                        label="Agents 2 & 3: Coder / Repair Model",
                        allow_custom_value=True,
                    )
                    critic_model_dd = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value="ollama/qwen2.5-coder:7b",
                        label="Agent 4: Design Critic Model",
                        allow_custom_value=True,
                    )
                with gr.Row():
                    force_full_cb = gr.Checkbox(
                        value=False,
                        label="Force Full 4-Agent Pipeline (Bypass Fast-Path Router)",
                    )
                    fallback_cb = gr.Checkbox(
                        value=True,
                        label="Auto-Fallback to Local Ollama on Cloud Rate Limit (429/503)",
                    )
                api_key_input = gr.Textbox(
                    label="Gemini API Key (Optional if using local Ollama or .env)",
                    value=os.environ.get("GEMINI_API_KEY", ""),
                    type="password",
                )

            with gr.Row():
                generate_btn = gr.Button("Generate & Validate 3D CAD", variant="primary")
                approve_btn = gr.Button("Approve & Save to RAG")
                clear_btn = gr.Button("Clear", variant="secondary")

            status_box = gr.Textbox(label="OpenCASCADE Kernel Status", interactive=False)
            rag_feedback_box = gr.Textbox(label="RAG Memory Status", interactive=False)

            with gr.Tabs():
                with gr.Tab("Agent Execution Trace"):
                    trace_output = gr.Textbox(
                        label="Multi-Agent Orchestration Log",
                        lines=14,
                        interactive=False,
                    )
                with gr.Tab("Generated build123d Script"):
                    code_output = gr.Code(
                        label="Parametric Python Code",
                        language="python",
                    )

        with gr.Column(scale=6):
            viewer_3d = gr.Model3D(
                label="Interactive 3D B-Rep Preview (.glb)",
                height=520,
            )
            step_download = gr.File(label="Download Exact CAD Solid (.step)")

    gr.Examples(
        examples=[
            [
                "Create a flanged pipe collar with a 100mm diameter base flange (10mm thick), "
                "a 45mm diameter central hub extending 35mm above the flange, a 32mm central through-bore, "
                "and 6 bolt holes (8mm diameter) on a 75mm pitch circle."
            ],
            [
                "A stepped cylindrical shaft 80mm total length: bottom 40mm dia x 25mm, "
                "middle 25mm dia x 35mm, top 15mm dia x 20mm."
            ],
            [
                "Design a sturdy NEMA-17 stepper motor L-bracket with mounting holes and corner fillets."
            ],
        ],
        inputs=[prompt_input],
    )

    generate_btn.click(
        fn=run_cad_pipeline,
        inputs=[
            prompt_input,
            planner_model_dd,
            coder_model_dd,
            critic_model_dd,
            force_full_cb,
            fallback_cb,
            api_key_input,
        ],
        outputs=[
            viewer_3d,
            step_download,
            status_box,
            code_output,
            trace_output,
            verified_prompt_state,
        ],
    )

    approve_btn.click(
        fn=approve_and_save_to_rag,
        inputs=[verified_prompt_state, code_output],
        outputs=[rag_feedback_box],
    )

    clear_btn.click(
        fn=clear_workspace,
        inputs=[],
        outputs=[
            prompt_input,
            viewer_3d,
            step_download,
            status_box,
            rag_feedback_box,
            code_output,
            trace_output,
            verified_prompt_state,
        ],
    )

if __name__ == "__main__":
    demo.launch()