"""FundSignal presentation layer."""

CSS = """
<style>
.stApp {color:#212C33}
.block-container {max-width:1380px;padding:2.2rem 3rem 3rem}
[data-testid="stSidebar"] {border-right:1px solid #163C51}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:18px}
[data-testid="stSidebar"] [data-testid="stImage"] img {
    background:white;border-radius:6px;max-height:134px;object-fit:contain;
}
[data-testid="stSidebar"] button {justify-content:flex-start;border-radius:6px;text-align:left}
[data-testid="stSkillsNudge"], [data-testid="stSkillsNudgeAnchor"] {display:none!important}
h1 {font-size:2rem;color:#082B43;font-weight:650;letter-spacing:-.025em;padding-bottom:.7rem}
h2,h3 {color:#082B43;letter-spacing:-.012em}
[data-testid="stMetric"] {
    background:white;border:1px solid #DAE3E9;border-top:2px solid #009D80;
    border-radius:6px;padding:.65rem .85rem;
}
[data-testid="stMetricValue"] {font-size:1.75rem;color:#082B43;font-weight:650}
[data-testid="stDataFrame"] {background:white}
@media(max-width:720px) {.block-container{padding:1.2rem 1rem}}
</style>
"""
