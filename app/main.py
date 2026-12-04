"""Run from the repository root with python -m streamlit run app/main.py."""
import base64
import os
import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from app import store, voice
from app.scenes import FRUITS, analyze, counts, preview, read_image

ROOT = Path(__file__).resolve().parents[1]
MODE = os.getenv("FRUITS_MODE", "model" if (ROOT / "ml/detector.py").exists() else "pretrained")
DB = Path(os.getenv("FRUITS_DB", store.DEFAULT_DB))
KCAL = {"apple": (52, 171688), "banana": (89, 173944), "pear": (57, 169118), "orange": (47, 169097)}
state = st.session_state


def date_label(scene):
    return datetime.fromisoformat(scene["created_at"]).astimezone().strftime("%d.%m.%Y · %H:%M")


def heading(text):
    st.html(f"<h1>{escape(text)}</h1>")


def download(data, label="Скачать CSV"):
    st.download_button(label, data or b"", file_name="fruits.csv", mime="text/csv",
                       disabled=not data, icon=":material/download:", width="stretch",
                       on_click="ignore")


def narration(scene):
    text = voice.describe(scene)
    try:
        audio = voice.speak(text)
    except Exception as exc:
        # Audio is optional: preserve detection, saving and CSV if synthesis fails.
        with st.expander("Описание снимка"):
            st.write(text)
            st.caption("Озвучка недоступна. Проверьте установку Silero по README.")
            if not isinstance(exc, FileNotFoundError):
                st.caption(str(exc))
        return
    player = st.components.v2.component(
        "fruit_voice", html=(ROOT / "app/player.html").read_text(),
        js=(ROOT / "app/player.js").read_text())
    player(data={"text": text, "audio": base64.b64encode(audio).decode(),
                 "peaks": voice.peaks(audio)}, key="voice_" + scene["id"])


def result(scene):
    if scene["detector"] == "YOLO11n-COCO":
        st.caption("YOLO11n обучена на COCO. Класс груши появится после дообучения на данных команды.")
    with st.container(key="preview"):
        st.image(preview(scene, True), width="stretch", output_format="PNG")
    total = len(scene["detections"])
    heading(f"Фруктов на фото — {total}" if total else "Фрукты не обнаружены")
    amounts = counts(scene["detections"])
    items = []
    for name, title, _ in FRUITS.values():
        n = amounts[name]
        kcal, fdc = KCAL[name]
        link = (f'<a href="https://fdc.nal.usda.gov/food-details/{fdc}/nutrients" '
                f'target="_blank">{kcal} ккал</a>') if n else ""
        items.append(f'<div class="{"found" if n else "zero"}">{title} <b>{n}</b>{link}</div>')
    st.html('<div class="counts">' + "".join(items) + "</div>")
    if total:
        st.caption("Калорийность на 100 г по данным USDA.")


def clear_upload():
    state.pop("result", None)
    state.pop("problem", None)


def intake():
    st.page_link(history_page, label="История", icon=":material/history:")
    photo, actions = st.columns([1.75, 1], gap="large")
    with actions, st.container(key="actions"):
        upload = st.file_uploader("Загрузить фото", ["jpg", "jpeg", "png"],
                                  label_visibility="collapsed", key="upload", on_change=clear_upload)
        if upload and "result" not in state and "problem" not in state:
            try:
                with st.spinner("Распознаём фрукты…"):
                    state.result = analyze(upload.getvalue(), upload.name, MODE)
            except ImportError as exc:
                state.problem = f"Не удалось подключить детектор. Проверьте установку по README. {exc}"
            except Exception as exc:
                # A failed prediction must not become a record with zero objects.
                state.problem = f"Не удалось обработать фото. {exc}"
        scene = state.get("result")
        download(store.as_csv([scene]) if scene else None)
        if scene:
            saved = state.get("saved_id") == scene["id"]
            if st.button("Сохранено" if saved else "Сохранить в историю", disabled=saved,
                         icon=":material/check:" if saved else ":material/bookmark_add:", width="stretch"):
                store.save(DB, scene)
                state.saved_id = scene["id"]
                st.rerun()
            player_slot = st.container()
            st.caption(f'Модель · {scene["detector"]}')
        if "problem" in state:
            st.error(state.problem)
            if upload:
                st.button("Повторить", on_click=clear_upload)
    with photo:
        if scene:
            result(scene)
        elif upload:
            try:
                image = read_image(upload.getvalue())
                image.thumbnail((1100, 800))
                st.image(image, width="stretch")
            except ValueError:
                pass  # The upload error is already shown beside the file.
        else:
            icon = base64.b64encode((ROOT / "app/fruit.svg").read_bytes()).decode()
            st.html(f'<div class="empty"><img src="data:image/svg+xml;base64,{icon}" alt=""></div>')
            heading("Фрукты на фото")
            st.html('<div class="muted">Яблоки, бананы, груши и апельсины</div>')


    if scene:
        with player_slot:
            narration(scene)


@st.dialog("Результат", width="large")
def detail(key):
    scene = store.load(DB, key)
    st.text(f'{scene["filename"]}  ·  {date_label(scene)}  ·  {scene["detector"]}')
    player_slot = st.container()
    result(scene)
    with player_slot:
        narration(scene)
    st.download_button("Скачать оригинал", scene["image"], file_name=scene["filename"],
                       icon=":material/image:", on_click="ignore")


def choose(key):
    if state["pick_" + key]:
        state.chosen.add(key)
    else:
        state.chosen.discard(key)


def gallery():
    st.page_link(home_page, label="К загрузке", icon=":material/arrow_back:")
    heading("История")
    records = store.history(DB)
    if not records:
        st.caption("Пока нет фотографий. После загрузки нажмите «Сохранить в историю».")
        return
    if "chosen" not in state:
        state.chosen = set()
    ids = [r["id"] for r in records]
    state.chosen.intersection_update(ids)
    page_size = 9
    pages = (len(ids) + page_size - 1) // page_size
    page = st.selectbox("Страница", range(1, pages + 1), width=140) if pages > 1 else 1
    visible = ids[(page-1)*page_size:page*page_size]
    with st.container(horizontal=True, vertical_alignment="center"):
        all_selected = len(ids) == len(state.chosen)
        if st.button("Снять выбор" if all_selected else "Выбрать все"):
            state.chosen = set() if all_selected else set(ids)
            for key in visible:
                state["pick_" + key] = key in state.chosen
            st.rerun()
        chosen = [key for key in ids if key in state.chosen]
        with st.container(width=230):
            download(store.export(DB, chosen) if chosen else None,
                     f"Скачать CSV ({len(chosen)})" if chosen else "Скачать CSV")
    with st.container(key="gallery"):
        for i, key in enumerate(visible):
            if i % 3 == 0:
                columns = st.columns(3)
            with columns[i % 3], st.container(border=True):
                scene = store.load(DB, key)
                thumb = preview(scene, True)
                thumb.thumbnail((540, 350))
                st.image(thumb, width="stretch")
                st.html(f'<div class="filename">{escape(scene["filename"])}</div>')
                st.caption(date_label(scene))
                summary = " · ".join(f"{title} {scene['counts'][name]}" for name, title, _ in
                                     FRUITS.values() if scene["counts"][name])
                st.write(summary or "Фрукты не обнаружены")
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    widget = "pick_" + key
                    if widget not in state:
                        state[widget] = key in state.chosen
                    st.checkbox("В CSV", key=widget, on_change=choose, args=(key,))
                    if st.button("Открыть", key="open_" + key):
                        detail(key)


st.set_page_config(page_icon="🍐", layout="wide")
st.html(ROOT / "app/style.css")
home_page = st.Page(intake, title="Фрукты на фото", default=True)
history_page = st.Page(gallery, title="История", url_path="history")
page = st.navigation([home_page, history_page], position="hidden")
try:
    page.run()
except (sqlite3.Error, OSError, ValueError) as exc:
    st.error(f"Не удалось завершить операцию. {exc}")
