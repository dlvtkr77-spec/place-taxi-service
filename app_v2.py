import json
import os
import re
from html import escape

import gradio as gr
from dotenv import load_dotenv
from google import genai

import settings


# ============================================================
# 환경변수 및 Gemini 설정
# ============================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        ".env 파일에서 GEMINI_API_KEY를 찾을 수 없습니다."
    )


# 이 모델은 변경하지 않습니다.
MODEL_NAME = "gemini-3.5-flash-lite"

client = genai.Client(api_key=API_KEY)


# Gemini에게 전달하는 이전 대화는 1턴으로 고정합니다.
HISTORY_TURNS = 1

SLOT_NAMES = [
    name for name, _ in settings.ASK_SLOTS
]

SLOT_QUESTIONS = dict(settings.ASK_SLOTS)


# ============================================================
# 상태 관리
# ============================================================

def create_initial_state():
    return {
        "current_index": 0,
        "slots": {
            name: ""
            for name in SLOT_NAMES
        },
        "chat_history": [],
        "completed": False,
        "dispatched": False,
    }


# ============================================================
# Gemini 처리
# ============================================================

def recent_history_text(chat_history):
    """
    Gemini에게 전달할 직전 1턴을 문자열로 만듭니다.

    1턴:
    사용자 메시지 1개 + 챗봇 응답 1개
    """
    if not chat_history:
        return "이전 대화 없음"

    recent_messages = chat_history[
        -(HISTORY_TURNS * 2):
    ]

    lines = []

    for message in recent_messages:
        role = message.get("role", "")
        content = message.get("content", "")

        if role == "user":
            lines.append(
                f"사용자: {content}"
            )

        elif role == "assistant":
            lines.append(
                f"챗봇: {content}"
            )

    return "\n".join(lines)


def extract_slot_value(
    slot_name,
    question,
    user_message,
    chat_history,
):
    """
    사용자 답변에서 현재 질문에 해당하는 값 하나를
    Gemini로 추출합니다.
    """
    previous_turn = recent_history_text(
        chat_history
    )

    prompt = f"""
너는 관광지와 택시 접수 정보를 추출하는 AI다.

현재 수집할 항목:
{slot_name}

챗봇의 현재 질문:
{question}

사용자의 현재 답변:
{user_message}

직전 대화 1턴:
{previous_turn}

규칙:
1. 현재 수집할 항목의 값만 추출한다.
2. 사용자의 현재 답변을 가장 중요하게 사용한다.
3. 설명을 작성하지 않는다.
4. 반드시 JSON 형식으로만 답한다.
5. 값을 찾을 수 없으면 빈 문자열을 반환한다.

출력 형식:
{{"value": "추출한 값"}}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )

    raw_text = response.text or ""

    cleaned_text = (
        raw_text
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )

    json_match = re.search(
        r"\{.*\}",
        cleaned_text,
        re.DOTALL,
    )

    if not json_match:
        return ""

    try:
        result = json.loads(
            json_match.group(0)
        )

        return str(
            result.get("value", "")
        ).strip()

    except json.JSONDecodeError:
        return ""


# ============================================================
# 영수증
# ============================================================

def create_receipt_html(state):
    slots = state["slots"]

    rows = []

    for slot_name in SLOT_NAMES:
        value = slots.get(slot_name, "")

        if value:
            display_value = escape(value)
            row_class = "receipt-row filled"
        else:
            display_value = "입력 대기"
            row_class = "receipt-row"

        rows.append(
            f"""
            <div class="{row_class}">
                <span class="receipt-label">
                    {escape(slot_name)}
                </span>

                <strong class="receipt-value">
                    {display_value}
                </strong>
            </div>
            """
        )

    filled_count = sum(
        1
        for value in slots.values()
        if value
    )

    if state["dispatched"]:
        status = """
        <div class="receipt-status dispatched">
            ✓ 배차가 완료되었습니다
        </div>
        """

    elif state["completed"]:
        status = """
        <div class="receipt-status ready">
            배차 요청 준비 완료
        </div>
        """

    else:
        status = f"""
        <div class="receipt-status waiting">
            정보 입력 중 ·
            {filled_count}/{len(SLOT_NAMES)}
        </div>
        """

    return f"""
    <div class="receipt">
        <div class="receipt-header">
            <div>
                <div class="receipt-small-title">
                    TAXI REQUEST
                </div>

                <h2>
                    관광지·택시 접수 영수증
                </h2>
            </div>

            <div class="turn-badge">
                turns = {HISTORY_TURNS}
            </div>
        </div>

        <div class="receipt-divider"></div>

        {''.join(rows)}

        <div class="receipt-divider"></div>

        {status}
    </div>
    """


# ============================================================
# 최종 정보
# ============================================================

def create_final_message(state):
    lines = []

    for slot_name in SLOT_NAMES:
        value = state["slots"][slot_name]

        lines.append(
            f"- **{slot_name}**: {value}"
        )

    summary = "\n".join(lines)

    return (
        "모든 정보가 입력되었습니다.\n\n"
        "### 최종 접수 정보\n\n"
        f"{summary}\n\n"
        "내용이 맞으면 아래의 "
        "**배차하기** 버튼을 눌러주세요."
    )


# ============================================================
# 사용자 메시지 처리
# ============================================================

def submit_message(
    user_message,
    state,
):
    user_message = (
        user_message or ""
    ).strip()

    if not user_message:
        return (
            state["chat_history"],
            state,
            create_receipt_html(state),
            "",
            gr.Button(visible=state["completed"]),
            gr.Textbox(interactive=True),
        )

    if state["dispatched"]:
        return (
            state["chat_history"],
            state,
            create_receipt_html(state),
            "",
            gr.Button(visible=False),
            gr.Textbox(interactive=False),
        )

    if state["completed"]:
        return (
            state["chat_history"],
            state,
            create_receipt_html(state),
            "",
            gr.Button(visible=True),
            gr.Textbox(interactive=False),
        )

    current_index = state["current_index"]

    slot_name = SLOT_NAMES[current_index]
    question = SLOT_QUESTIONS[slot_name]

    try:
        extracted_value = extract_slot_value(
            slot_name=slot_name,
            question=question,
            user_message=user_message,
            chat_history=state["chat_history"],
        )

    except Exception as error:
        error_message = (
            "Gemini 연결 중 오류가 발생했습니다.\n\n"
            f"`{type(error).__name__}: {error}`"
        )

        state["chat_history"].append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        state["chat_history"].append(
            {
                "role": "assistant",
                "content": error_message,
            }
        )

        return (
            state["chat_history"],
            state,
            create_receipt_html(state),
            "",
            gr.Button(visible=False),
            gr.Textbox(interactive=True),
        )

    if not extracted_value:
        bot_message = (
            "답변에서 정보를 확인하지 못했습니다.\n\n"
            f"{question}"
        )

        state["chat_history"].append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        state["chat_history"].append(
            {
                "role": "assistant",
                "content": bot_message,
            }
        )

        return (
            state["chat_history"],
            state,
            create_receipt_html(state),
            "",
            gr.Button(visible=False),
            gr.Textbox(interactive=True),
        )

    # 추출한 정보를 영수증 상태에 저장합니다.
    state["slots"][slot_name] = extracted_value

    state["chat_history"].append(
        {
            "role": "user",
            "content": user_message,
        }
    )

    state["current_index"] += 1

    if state["current_index"] >= len(SLOT_NAMES):
        state["completed"] = True

        bot_message = create_final_message(
            state
        )

        show_dispatch_button = True
        input_interactive = False

    else:
        next_slot = SLOT_NAMES[
            state["current_index"]
        ]

        bot_message = (
            f"**{slot_name}** 정보를 "
            f"`{extracted_value}`(으)로 저장했습니다.\n\n"
            f"{SLOT_QUESTIONS[next_slot]}"
        )

        show_dispatch_button = False
        input_interactive = True

    state["chat_history"].append(
        {
            "role": "assistant",
            "content": bot_message,
        }
    )

    return (
        state["chat_history"],
        state,
        create_receipt_html(state),
        "",
        gr.Button(
            visible=show_dispatch_button
        ),
        gr.Textbox(
            interactive=input_interactive
        ),
    )


# ============================================================
# 배차 처리
# ============================================================

def dispatch_taxi(state):
    if not state["completed"]:
        return (
            state["chat_history"],
            state,
            create_receipt_html(state),
            gr.Button(visible=False),
        )

    state["dispatched"] = True

    origin = state["slots"].get(
        "택시-출발지",
        "",
    )

    destination = state["slots"].get(
        "택시-도착지",
        "",
    )

    taxi_type = state["slots"].get(
        "택시-종류",
        "",
    )

    complete_message = (
        "✅ **배차가 완료되었습니다.**\n\n"
        f"- 출발지: **{origin}**\n"
        f"- 도착지: **{destination}**\n"
        f"- 택시 종류: **{taxi_type}**\n\n"
        "잠시 후 기사 정보와 도착 예정 시간이 "
        "안내됩니다."
    )

    state["chat_history"].append(
        {
            "role": "user",
            "content": "배차하기",
        }
    )

    state["chat_history"].append(
        {
            "role": "assistant",
            "content": complete_message,
        }
    )

    return (
        state["chat_history"],
        state,
        create_receipt_html(state),
        gr.Button(visible=False),
    )


# ============================================================
# 초기화
# ============================================================

def reset_application():
    new_state = create_initial_state()

    first_slot = SLOT_NAMES[0]
    first_question = SLOT_QUESTIONS[
        first_slot
    ]

    first_message = (
        "안녕하세요. 관광지 접수부터 "
        "택시 배차까지 도와드릴게요.\n\n"
        f"{first_question}"
    )

    new_state["chat_history"] = [
        {
            "role": "assistant",
            "content": first_message,
        }
    ]

    return (
        new_state["chat_history"],
        new_state,
        create_receipt_html(new_state),
        "",
        gr.Button(visible=False),
        gr.Textbox(interactive=True),
    )


# ============================================================
# 디자인
# ============================================================

CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

.page-title {
    text-align: center;
    margin: 8px 0 24px;
}

.page-title h1 {
    margin-bottom: 6px;
}

.page-title p {
    color: #64748b;
}

#chat-panel,
#receipt-panel {
    padding: 20px;
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    box-shadow:
        0 12px 34px
        rgba(15, 23, 42, 0.07);
}

#chatbot {
    height: 560px;
}

#dispatch-button {
    color: white;
    background: #16a34a;
    border: none;
    font-weight: 700;
}

.receipt {
    min-height: 590px;
    padding: 26px;
    color: #172033;
}

.receipt-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
}

.receipt-small-title {
    color: #64748b;
    font-size: 12px;
    letter-spacing: 0.16em;
}

.receipt-header h2 {
    margin: 6px 0 0;
    font-size: 23px;
}

.turn-badge {
    padding: 6px 10px;
    color: #1d4ed8;
    background: #eff6ff;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

.receipt-divider {
    margin: 22px 0 10px;
    border-top: 2px dashed #cbd5e1;
}

.receipt-row {
    display: flex;
    justify-content: space-between;
    gap: 20px;
    padding: 15px 2px;
    border-bottom: 1px solid #eef2f7;
}

.receipt-label {
    color: #64748b;
}

.receipt-value {
    color: #a0a8b5;
    text-align: right;
}

.receipt-row.filled .receipt-value {
    color: #172033;
}

.receipt-status {
    margin-top: 22px;
    padding: 14px;
    border-radius: 12px;
    text-align: center;
    font-weight: 700;
}

.receipt-status.waiting {
    color: #64748b;
    background: #f8fafc;
}

.receipt-status.ready {
    color: #c2410c;
    background: #fff7ed;
}

.receipt-status.dispatched {
    color: #15803d;
    background: #ecfdf5;
}
"""


# ============================================================
# Gradio 화면
# ============================================================

initial_state = create_initial_state()

first_slot = SLOT_NAMES[0]

first_message = (
    "안녕하세요. 관광지 접수부터 "
    "택시 배차까지 도와드릴게요.\n\n"
    f"{SLOT_QUESTIONS[first_slot]}"
)

initial_state["chat_history"] = [
    {
        "role": "assistant",
        "content": first_message,
    }
]


with gr.Blocks() as demo:
    gr.HTML(
        """
        <div class="page-title">
            <h1>🚕 관광지·택시 AI 접수</h1>
            <p>
                질문에 답하면 우측 영수증이
                실시간으로 완성됩니다.
            </p>
        </div>
        """
    )

    state = gr.State(initial_state)

    with gr.Row(equal_height=True):
        with gr.Column(
            scale=6,
            elem_id="chat-panel",
        ):
            gr.Markdown("### Gemini 챗봇")

            chatbot = gr.Chatbot(
                value=initial_state[
                    "chat_history"
                ],
                elem_id="chatbot",
                show_label=False,
            )

            with gr.Row():
                message_input = gr.Textbox(
                    placeholder="답변을 입력하세요",
                    show_label=False,
                    container=False,
                    scale=5,
                )

                send_button = gr.Button(
                    "보내기",
                    variant="primary",
                    scale=1,
                )

            dispatch_button = gr.Button(
                "🚕 배차하기",
                visible=False,
                elem_id="dispatch-button",
            )

            reset_button = gr.Button(
                "처음부터 다시"
            )

        with gr.Column(
            scale=5,
            elem_id="receipt-panel",
        ):
            receipt = gr.HTML(
                create_receipt_html(
                    initial_state
                )
            )

    submit_outputs = [
        chatbot,
        state,
        receipt,
        message_input,
        dispatch_button,
        message_input,
    ]

    send_button.click(
        fn=submit_message,
        inputs=[
            message_input,
            state,
        ],
        outputs=submit_outputs,
    )

    message_input.submit(
        fn=submit_message,
        inputs=[
            message_input,
            state,
        ],
        outputs=submit_outputs,
    )

    dispatch_button.click(
        fn=dispatch_taxi,
        inputs=[state],
        outputs=[
            chatbot,
            state,
            receipt,
            dispatch_button,
        ],
    )

    reset_button.click(
        fn=reset_application,
        inputs=None,
        outputs=[
            chatbot,
            state,
            receipt,
            message_input,
            dispatch_button,
            message_input,
        ],
    )


if __name__ == "__main__":
    demo.launch(
        css=CSS,
        inbrowser=True,
    )
