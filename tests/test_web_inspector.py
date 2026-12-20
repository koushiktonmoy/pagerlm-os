"""Tests the Localhost FastAPI + WebSocket OS Inspector endpoints (FR-9)."""

from __future__ import annotations

from pathlib import Path
import torch
from fastapi.testclient import TestClient
from transformers import LlamaConfig, LlamaForCausalLM

from pagerlm.config import SysGenConfig
from pagerlm.inference.engine import PagerLMEngine
from pagerlm.web.server import create_app
from test_milestone1 import _create_tiny_tokenizer


def test_localhost_web_inspector_endpoints_and_ws(tmp_path: Path) -> None:
    model_dir = tmp_path / "web_tiny_llama"
    model_dir.mkdir()
    hf_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        eos_token_id=None,
    )
    LlamaForCausalLM(hf_cfg).to(torch.float16).save_pretrained(
        str(model_dir), safe_serialization=True
    )
    _create_tiny_tokenizer(model_dir, vocab_size=64)

    sysgen = SysGenConfig()
    sysgen.system.model_id_or_path = str(model_dir)
    sysgen.system.cache_dir = str(tmp_path / "cache")
    sysgen.memory.layer_pool_frames = 2

    engine = PagerLMEngine(sysgen)
    app = create_app(engine, start_worker=True)

    with TestClient(app) as client:
        # 1. Dashboard HTML loads
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "PagerLM-OS" in r_html.text

        # 2. State & VFS manifest endpoints return expected OS structures
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        st = r_state.json()
        assert st["model"]["total_pages"] == 4
        assert len(st["frames"]) == 2

        # 3. Dynamic policy update
        r_pol = client.post(
            "/api/policy",
            json={"replacement_policy": "LRU", "step_delay_ms": 5},
        )
        assert r_pol.status_code == 200
        assert r_pol.json()["config"]["replacement_policy"] == "LRU"

        # 4. WebSocket receives INITIAL_STATE and live paging events on prompt submit
        with client.websocket_connect("/ws/events") as ws:
            first_msg = ws.receive_json()
            assert first_msg["type"] == "INITIAL_STATE"

            r_sub = client.post(
                "/api/submit",
                json={
                    "prompt": "tok3 tok4 tok5",
                    "max_new_tokens": 3,
                    "use_chat_template": False,
                },
            )
            assert r_sub.status_code == 200

            seen_types = set()
            for _ in range(40):
                ev = ws.receive_json()
                seen_types.add(ev["type"])
                if ev["type"] == "PCB_STATE" and ev["data"].get("state") == "TERMINATED":
                    break

            assert "PAGE_FAULT" in seen_types
            assert "TOKEN_EMIT" in seen_types
