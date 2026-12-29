import pandas as pd
import streamlit as st


def render_dataframe(
    df: pd.DataFrame,
    *,
    key: str | None = None,
    max_rows: int | None = None,
    height: int | str | None = "content",
) -> None:
    if df.empty:
        st.info("No rows available for this table.")
        return

    display_df = df.head(max_rows).copy() if max_rows else df.copy()
    column_config = {}

    for col in display_df.columns:
        if col.lower() in {"year", "start_year", "end_year"}:
            display_df[col] = display_df[col].astype(str)
            column_config[col] = st.column_config.TextColumn(col.replace("_", " ").title())

    effective_height = "content" if height is None else height

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config=column_config or None,
        height=effective_height,
        key=key,
    )
