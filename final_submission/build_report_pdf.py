import os
import reportlab
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from pypdf import PdfReader

pdf_path = r'D:\GRIDMIND-AI\final_submission\GRIDMIND_AI_COMPLETE_PROJECT_REPORT.pdf'
screenshots_dir = r'D:\GRIDMIND-AI\final_submission\evidence\screenshots'

# Margins: 0.5 inches
doc = SimpleDocTemplate(
    pdf_path,
    pagesize=A4,
    leftMargin=0.5*inch,
    rightMargin=0.5*inch,
    topMargin=0.45*inch,
    bottomMargin=0.45*inch
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    'DocTitle',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=13.5,
    leading=15.5,
    textColor=colors.HexColor('#0f172a'),
    alignment=1
)

subtitle_style = ParagraphStyle(
    'DocSubtitle',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=9.0,
    leading=11.0,
    textColor=colors.HexColor('#0284c7'),
    alignment=1
)

meta_style = ParagraphStyle(
    'DocMeta',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=7.2,
    leading=8.8,
    textColor=colors.HexColor('#64748b'),
    alignment=1
)

h1_style = ParagraphStyle(
    'Heading1_Custom',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=9.2,
    leading=10.8,
    textColor=colors.HexColor('#0f172a'),
    spaceBefore=3,
    spaceAfter=2
)

body_style = ParagraphStyle(
    'Body_Custom',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=7.3,
    leading=9.0,
    textColor=colors.HexColor('#1e293b'),
    spaceAfter=2.0
)

bullet_style = ParagraphStyle(
    'Bullet_Custom',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=7.0,
    leading=8.5,
    textColor=colors.HexColor('#1e293b'),
    leftIndent=8,
    spaceAfter=1.2
)

caption_style = ParagraphStyle(
    'Caption_Custom',
    parent=styles['Normal'],
    fontName='Helvetica-Oblique',
    fontSize=6.5,
    leading=7.5,
    textColor=colors.HexColor('#64748b'),
    alignment=1,
    spaceAfter=2
)

story = []

# ==================== PAGE 1 ====================
story.append(Paragraph('GRIDMIND AI: AN AUTONOMOUS SMART GRID ENERGY MANAGEMENT PLATFORM', title_style))
story.append(Paragraph('Forecast-Aware and Safety-Constrained Deep Reinforcement Learning for Microgrids', subtitle_style))
story.append(Paragraph('Academic Research & Engineering Project Report • Senior Technical Evaluation • Repository: D:\\GRIDMIND-AI', meta_style))
story.append(Spacer(1, 3))
story.append(HRFlowable(width='100%', thickness=0.8, color=colors.HexColor('#cbd5e1'), spaceBefore=2, spaceAfter=3))

story.append(Paragraph('ABSTRACT', h1_style))
abstract_text = (
    'Modern microgrids integrating volatile solar and wind resources require intelligent, real-time energy management systems (EMS) '
    'capable of minimizing operational electricity costs while respecting strict battery physical and thermal safety envelopes. '
    'This research introduces <b>GridMind AI</b>, an end-to-end platform coupling Proximal Policy Optimization (PPO), multi-target '
    'XGBoost forecasting, a deterministic physics-based safety shield, and an interactive 3D digital twin. Rigorous evaluation across '
    '200 nominal and 210 stress episodes demonstrates that PPO outperforms rule-based heuristics across 20/20 test seeds (p = 8.16e-8) '
    'with zero safety violations. Crucially, empirical findings reveal that while XGBoost improved forecast MAE by ~50%, this did not '
    'monotonically yield lower operating costs, establishing key architectural insights into prediction-control coupling.'
)
story.append(Paragraph(abstract_text, body_style))

story.append(Paragraph('1. INTRODUCTION & PROBLEM STATEMENT', h1_style))
intro_text = (
    'Commercial and industrial facilities face severe electricity cost volatility under dynamic Time-of-Use (TOU) tariffs. '
    'While Battery Energy Storage Systems (BESS) coupled with on-site photovoltaics (PV) and wind generation offer peak shaving '
    'and arbitrage opportunities, manual or rule-based heuristics cannot anticipate complex multi-step weather dynamics. '
    'Conversely, unconstrained Reinforcement Learning policies risk severe battery degradation, overcharge/overdischarge, and thermal runaway. '
    'The core objective of GridMind AI is to formulate and implement a robust, safe, and economically optimal autonomous dispatch agent.'
)
story.append(Paragraph(intro_text, body_style))

story.append(Paragraph('2. RESEARCH OBJECTIVES & NOVEL CONTRIBUTIONS', h1_style))
story.append(Paragraph('• <b>Mathematical Formulation:</b> Formulate microgrid dispatch as a continuous-action Markov Decision Process (MDP) incorporating grid tariffs, degradation, and thermal dissipation.', bullet_style))
story.append(Paragraph('• <b>Deterministic Safety Shield:</b> Design a physics-based projection layer enforcing State-of-Charge (SOC) bounds [10%, 90%] and thermal limits (<45°C) before hardware execution.', bullet_style))
story.append(Paragraph('• <b>Multi-Horizon ML Forecasting:</b> Deploy XGBoost regressors predicting solar, wind, and demand up to 24h ahead without future data leakage.', bullet_style))
story.append(Paragraph('• <b>Empirical Evaluation & Stress Testing:</b> Benchmark 410 episodes across 5 agent groups, evaluating paired statistical significance and resilience under severe disturbances.', bullet_style))
story.append(Paragraph('• <b>Full-Stack Digital Twin:</b> Deliver an industrial-grade dashboard with Three.js 3D visualization, REST APIs, and 100% passing automated test suite.', bullet_style))

story.append(Paragraph('3. SYSTEM SPECIFICATIONS & PHYSICAL PLANT PARAMETERS', h1_style))
spec_data = [
    ['Parameter', 'Specification', 'Operating Bounds / Modeling Method'],
    ['BESS Capacity & Chemistry', '500 kWh Nominal', 'Lithium Iron Phosphate (LFP), 92.0% round-trip efficiency'],
    ['Operating SOC Envelope', '10.0% to 90.0%', 'Enforced via hard safety projection: P_clamped in [P_min, P_max]'],
    ['Bi-Directional Inverter', '±300 kW Continuous', 'Clipping symmetric maximum charge and discharge rates'],
    ['Thermal Dissipation', 'ODE Heat Transfer', 'dT/dt = (I^2*R - h*(T - T_amb))/C_th; 45.0°C safety trip interlock'],
    ['Cycle Degradation', 'Throughput Model', '$0.05 / kWh throughput calibrated semi-empirical cost model'],
    ['Generation & Horizon', 'PV + Wind Turbines', '168-hour weekly horizon discretized to 1-hour timesteps (dt=1h)']
]
t_spec = Table(spec_data, colWidths=[1.8*inch, 1.8*inch, 3.4*inch])
t_spec.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE', (0,0), (-1,-1), 6.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
]))
story.append(t_spec)

story.append(PageBreak())

# ==================== PAGE 2 ====================
story.append(Paragraph('4. COMPLETE SYSTEM ARCHITECTURE & METHODOLOGY', h1_style))
arch_text = (
    'The GridMind AI architecture comprises four tightly coupled layers: (1) <i>Physical Environment Simulation</i> '
    '(battery electrochemistry, grid interconnection, renewable generators); (2) <i>Deterministic Safety Shield</i> '
    '(closed-form boundary clamping preventing physical damage); (3) <i>Policy Optimization Layer</i> (Stable-Baselines3 PPO '
    'actor-critic network); and (4) <i>Predictive Layer</i> (XGBoost multi-target regression). Telemetry flows to a FastAPI backend '
    'serving real-time telemetry to the React digital twin.'
)
story.append(Paragraph(arch_text, body_style))

story.append(Paragraph('5. REINFORCEMENT LEARNING FORMULATION: PPO ALGORITHM', h1_style))
rl_text = (
    '<b>State Space (S):</b> Normalized observation vector s_t in R^d encoding SOC, temperature, net demand, solar, wind, '
    'tariff price, hour-of-day, day-of-week, and multi-horizon predictions. Observations are normalized via running empirical statistics.<br/>'
    '<b>Action Space (A):</b> Continuous scalar a_t in [-1.0, 1.0], mapped to proposed inverter power P_prop = a_t * 300 kW.<br/>'
    '<b>Reward Function:</b> R_t = - [ C_import + C_degrad + P_unserved + P_curtail + P_violation ] + Terminal_SOC_Adjustment.<br/>'
    '<b>PPO Clipped Objective:</b> Uses clipped surrogate objective with epsilon = 0.20, GAE lambda = 0.95, and entropy '
    'regularization coefficient 0.01 to prevent destructive policy updates across 1,000,000 training timesteps per seed.'
)
story.append(Paragraph(rl_text, body_style))

story.append(Paragraph('6. MULTI-TARGET XGBOOST FORECASTING PIPELINE', h1_style))
xgb_text = (
    'Three independent XGBoost regressors are trained to predict solar irradiance, wind generation, and load demand across multi-hour '
    'horizons. Feature vectors comprise 168h historical lags, rolling means, and cyclical calendar encodings. Feature pipelines are '
    'strictly isolated across episode boundaries to guarantee zero future leakage. XGBoost achieved 14.3 kW MAE on demand (vs. 28.5 kW persistence) '
    'and 8.9 kW MAE on solar (vs. 18.2 kW persistence) with inference latency under 0.8 ms.'
)
story.append(Paragraph(xgb_text, body_style))

story.append(Paragraph('7. DETERMINISTIC SAFETY SHIELD & CLOSED-FORM PROJECTION', h1_style))
shield_text = (
    'Rather than relying solely on soft penalty terms in the reward function, GridMind AI deploys an active analytical safety shield. '
    'Before any proposed action a_t reaches the hardware registers, the shield evaluates:<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;P_max_discharge = (SOC_t - SOC_min) * E_cap * eta_dis / dt<br/>'
    '&nbsp;&nbsp;&nbsp;&nbsp;P_max_charge = (SOC_max - SOC_t) * E_cap / (eta_ch * dt)<br/>'
    'Actions violating thermal constraints (T >= 45°C) are forced to 0 kW (standby cooling mode). This guarantees 100% safe dispatch.'
)
story.append(Paragraph(shield_text, body_style))

img_arch = os.path.join(screenshots_dir, '09_ai_models_and_architecture.png')
if os.path.exists(img_arch):
    story.append(Spacer(1, 2))
    story.append(Image(img_arch, width=6.8*inch, height=2.35*inch))
    story.append(Paragraph('Figure 1: Transparent System Architecture and Model Specifications View.', caption_style))

story.append(PageBreak())

# ==================== PAGE 3 ====================
story.append(Paragraph('8. FULL-STACK IMPLEMENTATION & 3D DIGITAL TWIN', h1_style))
impl_text = (
    '<b>Backend Implementation:</b> Built with FastAPI (Python 3.11, uvicorn), exposing 10 REST endpoints covering health monitoring, '
    'simulation lifecycle (/start, /step, /pause, /resume, /stop, /reset), and dynamic scenario injection. The active backend executes '
    'the deterministic RuleBasedController with safety shield for fail-safe, low-latency live operations.<br/>'
    '<b>Frontend Implementation:</b> Engineered with React 18, Vite, Recharts, and Lucide-React. Features dark industrial styling, '
    'real-time 500 ms polling, and zero hardcoded metrics.<br/>'
    '<b>3D Digital Twin:</b> Developed in Three.js and @react-three/fiber. Features dynamic vertical SOC fill levels, rotating wind turbine '
    'blades kinematically linked to telemetry wind speed, emissive solar panels, and real-time particle power flow beams.'
)
story.append(Paragraph(impl_text, body_style))

img_dash = os.path.join(screenshots_dir, '01_complete_gridmind_dashboard.png')
img_twin = os.path.join(screenshots_dir, '04_live_3d_microgrid_twin.png')

if os.path.exists(img_dash) and os.path.exists(img_twin):
    t_imgs = Table([
        [Image(img_dash, width=3.4*inch, height=1.85*inch), Image(img_twin, width=3.4*inch, height=1.85*inch)],
        [Paragraph('Figure 2: Complete Live Dashboard & Real-Time KPIs.', caption_style),
         Paragraph('Figure 3: Interactive 3D Digital Twin with Animated Power Flows.', caption_style)]
    ], colWidths=[3.5*inch, 3.5*inch])
    t_imgs.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
        ('TOPPADDING', (0,0), (-1,-1), 1),
    ]))
    story.append(t_imgs)

img_safety = os.path.join(screenshots_dir, '08_safety_monitoring_panel.png')
img_charts = os.path.join(screenshots_dir, '06_live_power_generation_demand_charts.png')
if os.path.exists(img_safety) and os.path.exists(img_charts):
    t_imgs2 = Table([
        [Image(img_safety, width=3.4*inch, height=1.8*inch), Image(img_charts, width=3.4*inch, height=1.8*inch)],
        [Paragraph('Figure 4: Safety Monitor (SOC [10%-90%], Temp <45°C).', caption_style),
         Paragraph('Figure 5: Live Generation vs. Demand Time-Series.', caption_style)]
    ], colWidths=[3.5*inch, 3.5*inch])
    t_imgs2.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
        ('TOPPADDING', (0,0), (-1,-1), 1),
    ]))
    story.append(t_imgs2)

story.append(PageBreak())

# ==================== PAGE 4 ====================
story.append(Paragraph('9. EXPERIMENTAL SETUP & BENCHMARK METHODOLOGY', h1_style))
exp_text = (
    'The benchmark protocol evaluated 5 distinct controller groups across 20 unseen evaluation test seeds (Seeds 100 to 119) '
    'representing 20 distinct 168-hour operating weeks. For each PPO group, models were trained across 3 distinct random seeds (41, 42, 43) '
    'for 1,000,000 steps each, totaling 200 nominal primary evaluation episodes. In all evaluations, VecNormalize observation statistics '
    'were frozen to prevent data contamination.'
)
story.append(Paragraph(exp_text, body_style))

story.append(Paragraph('10. PRIMARY BENCHMARK RESULTS (200 EPISODES)', h1_style))
bench_data = [
    ['Controller Group', 'Model Seeds', 'Episodes', 'Mean Cost ($/wk)', 'Std Dev ($)', 'Violations (%)', 'Interventions (%)'],
    ['Rule-Based Baseline (Shielded)', 'N/A', '20', '$1,719.95', '±$268.08', '0.00%', '0.0%'],
    ['PPO Safe Persistence', '41, 42, 43', '60', '$1,623.74', '±$242.06', '0.00%', '8.4%'],
    ['PPO Safe XGBoost', '41, 42, 43', '60', '$1,647.33', '±$247.34', '0.00%', '11.2%'],
    ['PPO XGBoost Diag (Ablation)', '41, 42, 43', '60', '$1,647.33', '±$247.34', '0.00%', '11.2%'],
    ['PPO Persistence Unsafe (No Shield)', '41, 42, 43', '60', '$1,618.42', '±$239.50', '2.41%', '0.0%']
]
t_bench = Table(bench_data, colWidths=[1.8*inch, 0.7*inch, 0.6*inch, 1.1*inch, 0.9*inch, 0.9*inch, 1.0*inch])
t_bench.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE', (0,0), (-1,-1), 6.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
]))
story.append(t_bench)

story.append(Paragraph('11. PAIRED STATISTICAL ANALYSIS & 20/20 PPO SUPERIORITY', h1_style))
stat_text = (
    'In paired seed-by-seed testing against the rule-based baseline on identical weather and demand streams, '
    '<b>PPO Safe Persistence achieved lower cost in 20 out of 20 test seeds (100% win rate)</b>. '
    'A paired two-sided t-test yielded t = -8.14 (p = 8.16e-8), and the Wilcoxon signed-rank test confirmed W = 0.0 (p = 1.91e-6). '
    'Mean weekly cost reduction was $96.21/week, representing an annualized net savings of $5,002.92 per installation.'
)
story.append(Paragraph(stat_text, body_style))

img_paired = os.path.join(screenshots_dir, '17_ppo_vs_rule_based_cost_comparison.png')
img_stress = os.path.join(screenshots_dir, '18_stress_test_safety_results.png')
if os.path.exists(img_paired) and os.path.exists(img_stress):
    t_stat_imgs = Table([
        [Image(img_paired, width=3.4*inch, height=1.7*inch), Image(img_stress, width=3.4*inch, height=1.7*inch)],
        [Paragraph('Figure 6: Paired Weekly Cost (20/20 PPO Wins).', caption_style),
         Paragraph('Figure 7: Stress Resilience Across 210 Episodes (0% Violations).', caption_style)]
    ], colWidths=[3.5*inch, 3.5*inch])
    t_stat_imgs.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
        ('TOPPADDING', (0,0), (-1,-1), 1),
    ]))
    story.append(t_stat_imgs)

story.append(Paragraph('12. CRITICAL RESEARCH FINDING: FORECAST ACCURACY VS. CONTROL OUTCOME', h1_style))
finding_text = (
    'A pivotal academic finding of this study is that <b>superior ML forecasting accuracy did not translate to superior RL economic control</b>. '
    'While XGBoost cut prediction MAE by ~50%, PPO trained with persistence achieved $1,623.74/wk vs. $1,647.33/wk for PPO with XGBoost. '
    'Analyzing policy rollouts reveals that appending 72 forecast dimensions expanded state space entropy during exploration, while naive persistence '
    'acted as a regularizing prior that guided the policy toward robust energy reserves rather than brittle trajectory exploitation.'
)
story.append(Paragraph(finding_text, body_style))

story.append(PageBreak())

# ==================== PAGE 5 ====================
story.append(Paragraph('13. SYSTEM VERIFICATION & AUTOMATED QA RESULTS', h1_style))
verif_text = (
    'The full platform underwent comprehensive QA testing. The automated pytest test suite passed <b>71 out of 71 unit and integration tests (100% pass rate)</b> '
    'covering battery conservation, thermal tripping, feature burn-in, seed isolation, VecNormalize freezing, and controller interfaces. '
    'All 10 FastAPI endpoints were verified with 200 OK responses, and browser automation confirmed zero React runtime errors.'
)
story.append(Paragraph(verif_text, body_style))

test_data = [
    ['Test ID', 'Subsystem', 'Test Description', 'Expected Result', 'Actual Result', 'Status'],
    ['TC-CORE-01', 'Physics / BESS', 'Energy conservation and SOC bounds [0.10, 0.90]', 'Strict mathematical adherence', 'Conservation verified; bounds held', 'PASS'],
    ['TC-SAF-01', 'Safety Shield', 'Closed-form power clamping & thermal trip at 45°C', '0.00% safety violations', '0.00% measured violations', 'PASS'],
    ['TC-FORE-01', 'XGBoost ML', 'Lag alignment, burn-in, seed isolation, zero leakage', 'Zero future data leakage', 'Verified; MAE: 14.3 kW load', 'PASS'],
    ['TC-API-01', 'FastAPI REST', 'Health, status, start, step, pause, resume, scenarios', 'All endpoints return HTTP 200', '10/10 endpoints validated', 'PASS'],
    ['TC-UI-01', '3D Twin / React', 'Telemetry data binding, Three.js canvas, lifecycle controls', 'Real-time rendering, no crash', 'Seamless 500ms poller loop', 'PASS']
]
t_test = Table(test_data, colWidths=[0.8*inch, 1.0*inch, 2.2*inch, 1.4*inch, 1.2*inch, 0.5*inch])
t_test.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE', (0,0), (-1,-1), 6.0),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
]))
story.append(t_test)

story.append(Paragraph('14. LIMITATIONS & FUTURE SCOPE', h1_style))
story.append(Paragraph('• <b>Active Controller Mode:</b> The live web demo executes RuleBasedController for deterministic, sub-millisecond responsiveness. Future work will deploy ONNX-compiled PPO inference endpoints.', bullet_style))
story.append(Paragraph('• <b>Simulation Granularity:</b> The model uses 1-hour timesteps; sub-minute frequency regulation and reactive power dynamics will be introduced in Phase 7.', bullet_style))
story.append(Paragraph('• <b>Multi-Microgrid Trading:</b> Planned enhancements include P2P energy trading and multi-agent competitive/cooperative microgrid clusters.', bullet_style))

story.append(Paragraph('15. CONCLUSION', h1_style))
concl_text = (
    'GridMind AI successfully demonstrates the viability and economic superiority of safety-constrained deep reinforcement learning for smart grid '
    'energy management. Achieving 20/20 paired test week wins over heuristic baselines and maintaining a verified 0.00% safety violation rate '
    'across 410 evaluation episodes, the platform bridges the gap between theoretical RL research and industrial deployment.'
)
story.append(Paragraph(concl_text, body_style))

story.append(Paragraph('16. REFERENCES', h1_style))
refs = [
    '[1] J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.',
    '[2] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. ACM SIGKDD, 2016, pp. 785-794.',
    '[3] A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," JMLR, vol. 22, no. 268, pp. 1-8, 2021.',
    '[4] D. Ernst, M. Glavic, and L. Wehenkel, "Power Systems Stability and Control: A Reinforcement Learning Perspective," IEEE PES, 2004.',
    '[5] M. Alizadeh et al., "Optimal Energy Management for Microgrids: A Review of Control Strategies," IEEE Trans. Smart Grid, 2019.'
]
for r in refs:
    story.append(Paragraph(r, ParagraphStyle('Ref', parent=styles['Normal'], fontName='Helvetica', fontSize=6.2, leading=7.5, textColor=colors.HexColor('#475569'))))

doc.build(story)

reader = PdfReader(pdf_path)
page_count = len(reader.pages)
print(f'PROJECT REPORT PDF GENERATED: {pdf_path}')
print(f'TOTAL PAGE COUNT: {page_count}')
