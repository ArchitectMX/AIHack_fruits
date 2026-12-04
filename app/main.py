"""Run from the repository root with python -m streamlit run app/main.py."""
import os
import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from app import store
from app.scenes import FRUITS, SAMPLE, analyze, counts, preview

MODE = os.getenv("FRUITS_MODE", "demo")
DB = Path(os.getenv("FRUITS_DB", store.DEFAULT_DB))
state = st.session_state


def date_label(record):
    return datetime.fromisoformat(record["created_at"]).astimezone().strftime("%d.%m.%Y · %H:%M:%S")


def show_photo(scene):
    with st.container(border=True, key="photo"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("**Снимок**")
            frames = st.toggle("Рамки", True, key="frames")
        st.image(preview(scene, frames), width="stretch", output_format="PNG")
        size = f'{scene["width"]} × {scene["height"]}'
        st.html(f'<div class="file"><span>{escape(scene["filename"])}</span><span>{size}</span></div>')
        if scene["detections"]:
            with st.expander("Уверенность и координаты"):
                st.caption("Координаты в пикселях от левого верхнего угла снимка.")
                st.dataframe([
                    {"Класс": d["class_name"], "Уверенность": f"{d['confidence']:.1%}",
                     **dict(zip(("x₁", "y₁", "x₂", "y₂"), d["xyxy"]))}
                    for d in scene["detections"]
                ], hide_index=True)


def tally(scene):
    amounts = counts(scene["detections"])
    rows = "".join(
        f'<div class="fruit"><i style="background:{color}"></i>{title}'
        f'<small>{name}</small><b>{amounts[name]}</b></div>'
        for name, title, color in FRUITS.values())
    title = "Демо-подсчёт" if scene["mode"] == "demo" else "Всего плодов"
    st.html(f'<div class="total">{title}<strong>{sum(amounts.values())} <small>шт.</small></strong></div>{rows}')
    if not scene["detections"]:
        st.caption("Целевые фрукты не обнаружены.")


def upload_changed():
    state.pop("scene", None)
    state.pop("problem", None)


def intake():
    left, right = st.columns([1.85, 1], gap="medium")
    with right:
        with st.container(border=True, key="intake"):
            st.markdown("**Загрузить снимок**")
            upload = st.file_uploader("Загрузить снимок", ["jpg", "jpeg", "png"],
                                      label_visibility="collapsed", key="upload", on_change=upload_changed)
            if "scene" not in state and "problem" not in state and (upload or MODE == "demo"):
                try:
                    raw = upload.getvalue() if upload else SAMPLE.read_bytes()
                    filename = upload.name if upload else "Пример · фруктовая партия.png"
                    with st.spinner("Обрабатываем снимок…"):
                        state.scene = analyze(raw, filename, MODE)
                except ImportError:
                    state.problem = "Не удалось подключить ml.detector. Проверьте модуль и зависимости модели."
                except Exception as exc:
                    # Detector errors must never be treated as empty predictions or demo results.
                    state.problem = f"Не удалось обработать снимок. {exc}"
            if "problem" in state:
                st.error(state.problem)
                st.button("Повторить", on_click=upload_changed)
                return
            if "scene" not in state:
                left.info("Загрузите JPEG или PNG, чтобы увидеть результаты подсчёта.")
                return
            scene = state.scene
            tally(scene)
            saved = state.get("saved_id") == scene["id"]
            if st.button("Сохранено в журнале" if saved else "Сохранить в журнал",
                         type="primary", disabled=saved, width="stretch",
                         icon=":material/check:" if saved else ":material/bookmark_add:"):
                store.save(DB, scene)
                state.saved_id = scene["id"]
                st.rerun()
    with left:
        show_photo(scene)


def journal():
    records = store.history(DB, MODE)
    if not records:
        st.info("В журнале пока пусто. Сохраните снимок на вкладке «Приёмка».")
        return
    labels = {r["id"]: f'{date_label(r)}  ·  {r["filename"]}  ·  {r["id"][:6]}' for r in records}
    rows = list(labels)
    selected = st.selectbox(f"Открыть запись (всего {len(rows)})", rows, format_func=labels.get)
    scene = store.load(DB, selected)
    left, right = st.columns([1.85, 1], gap="medium")
    with left:
        show_photo(scene)
    with right, st.container(border=True, key="journal"):
        tally(scene)
        st.markdown("**Экспорт результатов**")
        scope = st.selectbox("Выгрузить", ["Открытую запись", "Несколько записей", "Весь журнал"],
                             label_visibility="collapsed")
        if scope == "Несколько записей":
            ids = st.multiselect("Записи", rows, format_func=labels.get, placeholder="Выберите снимки")
        else:
            ids = rows if scope == "Весь журнал" else [selected]
        st.download_button(f"Скачать JSON ({len(ids)})", store.export(DB, ids),
                           file_name=f"fruits-{MODE}.json", mime="application/json",
                           icon=":material/download:", disabled=not ids, type="primary", width="stretch")
        st.caption("В файле будут названия снимков, даты, рамки и количество. Фото останутся в базе.")


def main():
    st.set_page_config(page_title="Долька · Журнал приёмки", page_icon="🍊", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    if MODE not in {"demo", "model"}:
        st.error("Укажите FRUITS_MODE=demo или FRUITS_MODE=model.")
        return
    with st.container(key="top", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html('<div class="brand"><i></i>Долька</div>', width="content")
        page = st.segmented_control("Раздел", ["Приёмка", "Журнал"], default="Приёмка",
                                    required=True, label_visibility="collapsed")
    st.title("Новая приёмка" if page == "Приёмка" else "Журнал приёмки", anchor=False)
    if MODE == "demo":
        st.html('<div class="demo"><b>Демо</b>Модель не подключена. На любом снимке показаны одни и те же пять условных рамок. Демо-записи хранятся отдельно.</div>')
    try:
        if page == "Приёмка":
            intake()
        else:
            journal()
    except (sqlite3.Error, OSError, ValueError) as exc:
        st.error(f"Не удалось завершить операцию. Проверьте файл базы и права доступа. {exc}")


main()
