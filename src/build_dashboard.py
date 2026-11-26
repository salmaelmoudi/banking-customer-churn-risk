"""
build_dashboard.py — 3-Tab Plotly HTML Dashboard for Banking Churn & Credit Risk
"""
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).parent.parent

def load_data():
    df = pd.read_csv(ROOT / 'data' / 'cleaned' / 'banking_customers_scored.csv')
    with open(ROOT / 'data' / 'powerbi_exports' / 'model_metrics.json', encoding='utf-8') as f:
        metrics = json.load(f)
    return df, metrics

def fig_to_html(fig, include_plotlyjs):
    return fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs)

def build_dashboard(df, metrics):
    # ============================================================
    # TAB 1 — Executive KPIs
    # ============================================================
    total = len(df)
    churned = df['exited'].sum()
    churn_rate = churned / total
    avg_balance = df['balance'].mean()
    high_risk = (df['risk_tier'] == 'High Risk').sum()

    fig_kpi = go.Figure()
    kpi_values = [total, churned, f"{churn_rate:.1%}", f"${avg_balance:,.0f}", high_risk]
    kpi_labels = ['Total Clients', 'Churned', 'Churn Rate', 'Avg Balance', 'High Risk']
    kpi_colors = ['#1a73e8', '#ea4335', '#fbbc04', '#34a853', '#ea4335']
    for i, (val, label, color) in enumerate(zip(kpi_values, kpi_labels, kpi_colors)):
        fig_kpi.add_trace(go.Indicator(
            mode='number',
            value=float(str(val).replace('%','').replace('$','').replace(',','')) if isinstance(val, str) else val,
            title={'text': label, 'font': {'size': 14}},
            number={'font': {'size': 32, 'color': color}},
            domain={'row': 0, 'column': i}
        ))
    fig_kpi.update_layout(
        grid={'rows': 1, 'columns': 5},
        height=160,
        margin=dict(t=20, b=10, l=10, r=10),
        paper_bgcolor='#f8f9fa'
    )

    # Churn by Geography bar
    geo_churn = df.groupby('geography').agg(
        total=('exited', 'count'),
        churned=('exited', 'sum')
    ).reset_index()
    geo_churn['rate'] = geo_churn['churned'] / geo_churn['total']
    fig_geo = px.bar(geo_churn, x='geography', y='rate', color='geography',
                     text=geo_churn['rate'].map(lambda x: f"{x:.1%}"),
                     title='Churn Rate by Geography',
                     color_discrete_map={'France':'#1a73e8','Germany':'#ea4335','Spain':'#34a853'},
                     labels={'rate':'Churn Rate','geography':'Country'})
    fig_geo.update_layout(height=320, showlegend=False, margin=dict(t=40,b=20))
    fig_geo.update_traces(textposition='outside')

    # Products vs Churn
    prod_churn = df.groupby('num_products')['exited'].mean().reset_index()
    prod_churn.columns = ['num_products', 'churn_rate']
    fig_prod = px.line(prod_churn, x='num_products', y='churn_rate',
                       markers=True, title='Churn Rate by Number of Products',
                       labels={'churn_rate':'Churn Rate','num_products':'# Products'})
    fig_prod.update_traces(line_color='#ea4335', line_width=3, marker_size=10)
    fig_prod.update_layout(height=320, margin=dict(t=40,b=20))

    # ============================================================
    # TAB 2 — Churn Analysis
    # ============================================================
    # Age distribution by churn
    fig_age = px.histogram(df, x='age', color='exited', barmode='overlay',
                           title='Age Distribution: Churned vs Retained',
                           color_discrete_map={0:'#1a73e8', 1:'#ea4335'},
                           labels={'exited':'Churned','age':'Age'},
                           opacity=0.75, nbins=30)
    fig_age.update_layout(height=360, margin=dict(t=40,b=20))

    # Balance vs Churn probability scatter
    sample = df.sample(min(2000, len(df)), random_state=42)
    fig_scatter = px.scatter(sample, x='balance', y='churn_pred_proba',
                             color='credit_risk_label',
                             title='Balance vs Churn Probability by Risk Label',
                             labels={'balance':'Account Balance','churn_pred_proba':'Churn Probability',
                                     'credit_risk_label':'Credit Risk'},
                             color_discrete_map={'Low':'#34a853','Medium':'#fbbc04','High':'#ea4335'},
                             opacity=0.6, size_max=6)
    fig_scatter.update_layout(height=360, margin=dict(t=40,b=20))

    # Confusion-style risk heatmap
    risk_geo = df.groupby(['geography','risk_tier'])['customer_id'].count().reset_index()
    risk_geo.columns = ['geography','risk_tier','count']
    pivot = risk_geo.pivot(index='geography', columns='risk_tier', values='count').fillna(0)
    fig_heat = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[[0,'#e8f5e9'],[0.5,'#fbbc04'],[1,'#ea4335']],
        text=pivot.values.astype(int),
        texttemplate='%{text}',
        textfont={"size":12}
    ))
    fig_heat.update_layout(title='Client Distribution: Geography × Risk Tier',
                           height=320, margin=dict(t=40,b=20))

    # ============================================================
    # TAB 3 — Credit Risk & Model
    # ============================================================
    # Risk tier pie
    risk_counts = df['risk_tier'].value_counts().reset_index()
    risk_counts.columns = ['tier', 'count']
    fig_pie = px.pie(risk_counts, values='count', names='tier',
                     title='Credit Risk Distribution',
                     color='tier',
                     color_discrete_map={'Low Risk':'#34a853','Medium Risk':'#fbbc04','High Risk':'#ea4335'})
    fig_pie.update_layout(height=320, margin=dict(t=40,b=20))

    # Credit score distribution by risk
    fig_cs = px.box(df, x='credit_risk_label', y='credit_score',
                    color='credit_risk_label',
                    title='Credit Score Distribution by Risk Label',
                    color_discrete_map={'Low':'#34a853','Medium':'#fbbc04','High':'#ea4335'},
                    labels={'credit_score':'Credit Score','credit_risk_label':'Risk Label'})
    fig_cs.update_layout(height=320, showlegend=False, margin=dict(t=40,b=20))

    # Model metrics card
    auc = metrics['cv_roc_auc_mean']
    fig_model = go.Figure()
    fig_model.add_trace(go.Indicator(
        mode='gauge+number',
        value=auc * 100,
        title={'text': 'CV ROC-AUC Score (%)'},
        gauge={
            'axis': {'range': [50, 100]},
            'bar': {'color': '#1a73e8'},
            'steps': [
                {'range': [50, 70], 'color': '#ea4335'},
                {'range': [70, 85], 'color': '#fbbc04'},
                {'range': [85, 100], 'color': '#34a853'}
            ],
            'threshold': {'line': {'color': 'black', 'width': 3}, 'thickness': 0.8, 'value': auc*100}
        },
        domain={'x': [0.1, 0.9], 'y': [0.1, 0.9]}
    ))
    fig_model.update_layout(height=320, margin=dict(t=60,b=20))

    # ============================================================
    # BUILD HTML
    # ============================================================
    tab1_html = (
        fig_to_html(fig_kpi, 'cdn') +
        '<div style="display:flex;gap:16px">' +
        '<div style="flex:1">' + fig_to_html(fig_geo, False) + '</div>' +
        '<div style="flex:1">' + fig_to_html(fig_prod, False) + '</div>' +
        '</div>'
    )
    tab2_html = (
        fig_to_html(fig_age, False) +
        '<div style="display:flex;gap:16px">' +
        '<div style="flex:1">' + fig_to_html(fig_scatter, False) + '</div>' +
        '<div style="flex:1">' + fig_to_html(fig_heat, False) + '</div>' +
        '</div>'
    )
    tab3_html = (
        '<div style="display:flex;gap:16px">' +
        '<div style="flex:1">' + fig_to_html(fig_pie, False) + '</div>' +
        '<div style="flex:1">' + fig_to_html(fig_model, False) + '</div>' +
        '</div>' +
        fig_to_html(fig_cs, False)
    )

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Banking Churn & Credit Risk Dashboard</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f0f4f8; }}
  .header {{ background: linear-gradient(135deg, #1a73e8, #0d47a1); color: white; padding: 24px 32px; }}
  .header h1 {{ margin: 0 0 4px; font-size: 24px; }}
  .header p {{ margin: 0; opacity: 0.85; font-size: 13px; }}
  .tab-bar {{ background: white; border-bottom: 2px solid #e0e0e0; padding: 0 32px; display: flex; gap: 0; }}
  .tab {{ padding: 14px 24px; cursor: pointer; font-weight: 600; font-size: 14px; color: #5f6368;
           border-bottom: 3px solid transparent; transition: all .2s; }}
  .tab:hover {{ color: #1a73e8; }}
  .tab.active {{ color: #1a73e8; border-bottom-color: #1a73e8; }}
  .tab-content {{ display: none; padding: 24px 32px; }}
  .tab-content.active {{ display: block; }}
  .badge {{ display: inline-block; background: #e8f0fe; color: #1a73e8; padding: 3px 10px;
             border-radius: 12px; font-size: 12px; font-weight: 600; margin-left: 8px; }}
  .badge.red {{ background: #fce8e6; color: #ea4335; }}
  .badge.green {{ background: #e6f4ea; color: #34a853; }}
</style>
</head>
<body>
<div class="header">
  <h1>Banking Churn & Credit Risk Intelligence</h1>
  <p>XGBoost Model | {metrics['total_clients']:,} Clients | ROC-AUC {metrics['cv_roc_auc_mean']:.3f} | 
  Churn Rate {metrics['churn_rate']:.1%} | Salma El Moudi — Data Analyst/Scientist Portfolio</p>
</div>
<div class="tab-bar">
  <div class="tab active" onclick="showTab('tab1',this)">Executive KPIs <span class="badge">{metrics['total_clients']:,} clients</span></div>
  <div class="tab" onclick="showTab('tab2',this)">Churn Analysis <span class="badge red">{metrics['churned_clients']:,} churned</span></div>
  <div class="tab" onclick="showTab('tab3',this)">Credit Risk & Model <span class="badge green">AUC {metrics['cv_roc_auc_mean']:.3f}</span></div>
</div>
<div id="tab1" class="tab-content active">{tab1_html}</div>
<div id="tab2" class="tab-content">{tab2_html}</div>
<div id="tab3" class="tab-content">{tab3_html}</div>
<script>
function showTab(id, el) {{
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  el.classList.add('active');
}}
</script>
</body>
</html>"""

    dash_dir = ROOT / 'dashboard'
    dash_dir.mkdir(exist_ok=True)
    out_path = dash_dir / 'banking_risk_dashboard.html'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    size_kb = out_path.stat().st_size / 1024
    print(f"Dashboard saved: {out_path} ({size_kb:.0f} KB)")
    return str(out_path)


if __name__ == '__main__':
    df, metrics = load_data()
    build_dashboard(df, metrics)
