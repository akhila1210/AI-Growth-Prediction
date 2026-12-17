"""
Synthetic "AI Growth" dataset generator (regression target: ai_growth_index).
Each row = one country in one year. 157 countries x 29 years (1996-2024) = 4553 rows, 67 columns.

Run from the project folder:  python scripts/make_ai_growth_dataset.py
It writes data/raw/ai_growth_dataset_large.csv
All values are SIMULATED for learning purposes, not real statistics.
"""
from pathlib import Path
import numpy as np, pandas as pd

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai_growth_dataset_large.csv"

rng = np.random.default_rng(42)

# country:tier  (tier 0=low, 1=lower-mid, 2=upper-mid, 3=high income)
regions = {
 "North America": "United States:3,Canada:3,Mexico:2",
 "Europe": "Germany:3,France:3,United Kingdom:3,Italy:3,Spain:3,Netherlands:3,Sweden:3,Norway:3,Finland:3,Denmark:3,Switzerland:3,Austria:3,Belgium:3,Ireland:3,Portugal:3,Poland:2,Czechia:3,Hungary:2,Romania:2,Greece:3,Ukraine:1,Serbia:2,Bulgaria:2,Croatia:3,Slovakia:3,Estonia:3,Lithuania:3,Latvia:3,Belarus:2,Slovenia:3,Luxembourg:3,Iceland:3,Cyprus:3,Malta:3,Albania:2,North Macedonia:2,Moldova:1,Bosnia and Herzegovina:2,Georgia:2,Armenia:2,Azerbaijan:2",
 "Asia": "China:2,India:1,Japan:3,South Korea:3,Singapore:3,Indonesia:1,Vietnam:1,Thailand:2,Malaysia:2,Philippines:1,Pakistan:1,Bangladesh:1,Sri Lanka:1,Nepal:0,Kazakhstan:2,Uzbekistan:1,Taiwan:3,Hong Kong:3,Cambodia:1,Myanmar:0,Mongolia:1,Laos:1,Bhutan:1,Brunei:3,Kyrgyzstan:1,Tajikistan:0,Turkmenistan:2,Afghanistan:0,Timor-Leste:1",
 "Middle East": "United Arab Emirates:3,Saudi Arabia:3,Israel:3,Turkey:2,Iran:2,Qatar:3,Kuwait:3,Jordan:1,Oman:3,Iraq:2,Lebanon:2,Bahrain:3,Syria:1,Yemen:0,Libya:2,Palestine:1",
 "Africa": "Nigeria:1,Egypt:1,South Africa:2,Kenya:1,Ethiopia:0,Ghana:1,Morocco:1,Tanzania:0,Algeria:1,Tunisia:1,Rwanda:0,Uganda:0,Senegal:1,Cameroon:1,Ivory Coast:1,Zambia:1,Zimbabwe:1,Angola:1,Mozambique:0,Botswana:2,Namibia:2,Mauritius:2,DR Congo:0,Sudan:0,Madagascar:0,Mali:0,Malawi:0,Burkina Faso:0,Niger:0,Chad:0,Gabon:2,Mauritania:1,Benin:0,Togo:0,Sierra Leone:0,Liberia:0,Eswatini:1,Lesotho:1,Guinea:0,Somalia:0",
 "South America": "Brazil:2,Argentina:2,Chile:3,Colombia:2,Peru:2,Uruguay:3,Ecuador:2,Venezuela:2,Bolivia:1,Paraguay:2,Costa Rica:2,Panama:3,Dominican Republic:2,Guatemala:1,Cuba:2,Honduras:1,El Salvador:1,Nicaragua:1,Jamaica:2,Trinidad and Tobago:3,Haiti:0,Guyana:2",
 "Oceania": "Australia:3,New Zealand:3,Fiji:1,Papua New Guinea:1,Samoa:1,Vanuatu:1",
}
rows = []
for reg, s in regions.items():
    for item in s.split(","):
        c, t = item.rsplit(":", 1); rows.append((c, reg, int(t)))
countries = pd.DataFrame(rows, columns=["country", "region", "tier"])
years = np.arange(1996, 2025)
income_names = {0: "Low", 1: "Lower-Middle", 2: "Upper-Middle", 3: "High"}

clip = lambda x, lo, hi: np.clip(x, lo, hi)
data = []
extra = []
for _, c in countries.iterrows():
    tier = c.tier
    # country-level fixed traits
    dev = rng.normal([0.12, 0.30, 0.52, 0.78][tier], 0.07)           # development level 0-1
    pop0 = float(np.exp(rng.normal([2.6, 3.0, 2.9, 2.3][tier], 1.1)))  # million
    big = {"China":1260,"India":1050,"United States":282,"Indonesia":210,"Brazil":175,"Pakistan":145,"Nigeria":122,"Bangladesh":130,
           "Japan":127,"Mexico":100,"Russia":146,"Germany":82,"Vietnam":80,"Egypt":68,"Turkey":64,"Iran":66,"Ethiopia":67,"Thailand":63,
           "United Kingdom":59,"France":60,"Italy":57,"South Africa":44,"South Korea":47,"Colombia":40,"Spain":41,"Ukraine":49,"Kenya":31,
           "Argentina":37,"Canada":31,"Poland":38,"Philippines":78,"DR Congo":47,"Tanzania":34,"Algeria":31,"Sudan":27,"Iraq":24,"Uzbekistan":24}
    pop0 = big.get(c.country, pop0)
    growth_speed = rng.uniform(0.7, 1.4)                              # how fast it catches up
    strategy_year = int(rng.choice(np.arange(2016, 2027), p=np.array([2,4,8,12,14,14,12,10,8,6,4])/94))
    if tier == 3: strategy_year = int(clip(strategy_year - rng.integers(0, 3), 2016, 2026))
    eng0 = clip(dev * 70 + rng.normal(0, 12), 5, 95)
    law_bias = rng.normal(0, 8)
    for y in years:
        t = y - 2000
        tech_wave = 1 / (1 + np.exp(-(y - 2016) / 3.2))               # S-curve: AI boom after ~2012-2020
        d = clip(dev + 0.012 * t * growth_speed * (1.15 - dev) + rng.normal(0, 0.01), 0.02, 0.99)
        pop = pop0 * (1.012 ** (y - 2000)) * rng.normal(1, 0.004)
        gdp = np.exp(6.3 + 4.6 * d + 0.02 * t + rng.normal(0, 0.08))
        internet = clip(100 / (1 + np.exp(-(y - (2022 - 18 * d)) / 4.5)) * (0.5 + 0.5 * d) + rng.normal(0, 2) + 8 * d, 0.5, 99)
        speed = clip(np.exp(1.0 + 3.4 * d + 0.07 * t) * rng.lognormal(0, 0.15), 0.5, 400)
        mobile = clip(10 + 120 * d * (0.4 + 0.6 * t / 24) + rng.normal(0, 6), 2, 190)
        elec = clip(30 + 72 * d + rng.normal(0, 3), 15, 100)
        rnd = clip(0.1 + 3.2 * d ** 1.6 + 0.02 * t * d + rng.normal(0, 0.15), 0.02, 5.2)
        stem = clip(300 * d + 8 * t * d + rng.normal(0, 35), 10, 1000)
        literacy = clip(45 + 55 * d + rng.normal(0, 2), 30, 100)
        urban = clip(20 + 65 * d + 0.3 * t + rng.normal(0, 3), 8, 98)
        english = clip(eng0 + 0.3 * t + rng.normal(0, 3), 5, 100)
        doing = clip(35 + 50 * d + rng.normal(0, 5) , 15, 95)
        regq = clip(-1.5 + 3.5 * d + rng.normal(0, 0.3), -2.5, 2.5)
        cpi = clip(15 + 75 * d + rng.normal(0, 7) , 8, 95)
        privacy = clip(10 + 65 * d * (0.3 + 0.7 * tech_wave) + law_bias + rng.normal(0, 5), 0, 100)
        infra = clip(0.30 * internet + 0.25 * np.log1p(speed) * 12 + 0.2 * elec + 0.25 * mobile / 1.9 + rng.normal(0, 3), 2, 100)
        strategy = int(y >= strategy_year)
        yrs_since = max(0, y - strategy_year) if strategy else 0
        gov_ai = max(0.0, (0.0002 * gdp * pop / 100) * (0.2 + tech_wave) * (strategy * 3 + 0.4) * rng.lognormal(0, 0.4))
        talent_base = d ** 1.7 * (0.05 + tech_wave) * stem / 100
        papers = rng.poisson(max(0.5, 4 + 2200 * talent_base * np.sqrt(pop) / 40 * (1 + 0.12 * strategy)))
        patents = rng.poisson(max(0.2, 0.002 * papers * (gdp ** 0.35) * (0.3 + rnd) * tech_wave + 0.1))
        ai_eng = clip(80 * talent_base * (1 + 0.15 * strategy) * rng.lognormal(0, 0.25), 0.05, 400)
        uni_prog = rng.poisson(max(0.3, 0.6 + 0.8 * ai_eng ** 0.8 * np.sqrt(pop) / 3 * (0.3 + tech_wave)))
        cloud = clip(100 * tech_wave * d ** 0.9 * (infra / 100) ** 0.5 + rng.normal(0, 4), 0.5, 95)
        dcs = rng.poisson(max(0.3, 0.012 * gdp ** 0.45 * pop ** 0.4 * (infra / 50) * (0.2 + tech_wave)))
        gpu = max(0.01, 0.02 * dcs ** 1.15 * (0.1 + tech_wave ** 2) * rng.lognormal(0, 0.5))
        super_c = rng.poisson(clip(0.0005 * gpu * 10 * d, 0, 12))
        startups = rng.poisson(max(0.3, 0.05 * ai_eng * np.sqrt(pop) * (0.5 + doing / 50) * (0.1 + tech_wave) * 3))
        vc = max(0.0, startups * rng.lognormal(0.2 + 1.2 * d, 0.8) * (0.1 + tech_wave) * 0.8)
        fdi = max(0.0, 0.0006 * gdp * pop * (doing / 60) * (0.5 + regq / 3 + 0.5) * rng.lognormal(0, 0.5))
        techx = clip(1 + 14 * d ** 1.4 * (0.4 + 0.6 * tech_wave) + rng.normal(0, 1.5), 0.2, 40)
        salary = max(4000, (6000 + 0.9 * gdp ** 0.95 * 2.2) * (0.6 + 0.9 * tech_wave) * rng.lognormal(0, 0.1))
        opensrc = rng.poisson(max(0.5, 1.5 * ai_eng * np.sqrt(pop) * (0.3 + english / 100) * tech_wave * 2))
        enterprise = clip(100 * tech_wave ** 1.2 * (0.25 * d + 0.35 * cloud / 100 + 0.2 * infra / 100 + 0.2 * (ai_eng / 150) ** 0.5) * 1.4
                          + 4 * strategy + rng.normal(0, 3), 0, 92)
        migration = ai_eng * np.sqrt(pop) * 0.4 * ((salary / 40000) - 1 + 0.6 * (cpi / 100) - 0.5) * (0.2 + tech_wave) + rng.normal(0, 8)
        # ----- target: AI Growth Index (0-100) = weighted, partly nonlinear, plus noise -----
        score = (
            0.18 * infra + 0.14 * cloud + 0.12 * (np.log1p(ai_eng) / np.log(401)) * 100
            + 0.10 * (np.log1p(papers) / np.log(3000)) * 100 + 0.08 * (np.log1p(gpu) / np.log(300)) * 100
            + 0.07 * (np.log1p(startups) / np.log(800)) * 100 + 0.06 * clip(rnd / 4 * 100, 0, 100)
            + 0.05 * (privacy) + 0.05 * (regq + 2.5) * 20 + 0.05 * english + 0.04 * enterprise
            + 0.03 * (np.log1p(vc) / np.log(30000)) * 100
        )
        score = score * (0.55 + 0.45 * tech_wave) + 5 * strategy * min(1, yrs_since / 3 + 0.3) + rng.normal(0, 2.0)
        sc = clip(score, 0, 100)
        _x = lambda lo, hi: rng.uniform(lo, hi)
        extra.append([
            max(0, 0.9 * sc ** 1.3 * (0.2 + tech_wave) * rng.lognormal(0, 0.3)),                       # ai_job_postings_per_100k
            clip(sc * 0.6 * (0.3 + tech_wave) + english * 0.1 + rng.normal(0, 4), 0, 100),               # online_ai_course_enrollment_idx
            clip(20 + 70 * d * (0.4 + 0.6 * tech_wave) + rng.normal(0, 5), 3, 100),                      # gov_digital_services_index
            clip(100 * d ** 1.2 * tech_wave * 0.9 + rng.normal(0, 4), 0, 98),                            # fiber_coverage_pct
            clip(100 * max(0, (y - 2018) / 7) * d ** 1.1 + rng.normal(0, 4), 0, 98) if y >= 2018 else 0.0, # five_g_coverage_pct
            clip(5 + 80 * d * tech_wave * (1 + 0.3 * strategy) + law_bias + rng.normal(0, 5), 0, 100),   # ai_ethics_policy_score
            rng.poisson(max(0.5, papers * (2 + 6 * d) * 0.9)),                                           # ai_research_citations
            max(0.0, 40 * techx * (gdp ** 0.3) * (0.1 + tech_wave) * rng.lognormal(0, 0.6)),             # semiconductor_exports_musd
            max(0.0, 400 * d ** 2.2 * (0.1 + tech_wave) * rng.lognormal(0, 0.35)),                       # robots_per_10k_workers
            clip(1 + 22 * d * tech_wave * (internet / 100) ** 0.7 + rng.normal(0, 1.2), 0.2, 40),        # ecommerce_pct_retail
            clip(5 + 80 * d * tech_wave * (mobile / 190) ** 0.5 + rng.normal(0, 4), 1, 95),              # fintech_adoption_pct
            clip(sc * 0.55 * tech_wave + 8 * d + rng.normal(0, 4), 0, 90),                               # ai_adoption_healthcare_pct
            clip(sc * 0.65 * tech_wave + 6 * d + rng.normal(0, 4), 0, 92),                               # ai_adoption_manufacturing_pct
            clip(sc * 0.35 * tech_wave + 3 * d + rng.normal(0, 3), 0, 70),                               # ai_adoption_agriculture_pct
            rng.poisson(max(0.2, 0.15 * gov_ai ** 0.6 * (1 + 0.5 * strategy) + 0.1)),                    # public_sector_ai_projects
            clip(25 + 65 * d + rng.normal(0, 7) + 4 * strategy, 5, 100),                                 # cybersecurity_index
            clip(15 + 70 * d * (0.5 + 0.5 * tech_wave) + 0.2 * english + rng.normal(0, 4), 5, 100),      # digital_skills_score
            clip(12 + 28 * d + rng.normal(0, 4), 5, 55),                                                 # women_in_stem_pct
            clip(15 + 80 * d ** 0.8 + rng.normal(0, 12), 1, 100),                                        # renewable_energy_pct_electricity
            clip(0.22 - 0.1 * d + rng.normal(0, 0.03), 0.04, 0.4),                                       # electricity_price_usd_kwh
            clip(25 * (1 - d) ** 1.5 * (1.3 - tech_wave * 0.5) + rng.normal(0, 0.8), 0.3, 40),           # internet_cost_pct_income
            clip(18 + 22 * d + 0.35 * t + rng.normal(0, 1.2), 15, 48),                                   # median_age
            clip(3.0 - 2.0 * d + rng.normal(0, 1.4), -4, 8),                                             # labor_productivity_growth_pct
            rng.poisson(max(0.05, 0.4 * d ** 2 * np.sqrt(pop) * tech_wave)),                             # ai_conferences_hosted
            rng.poisson(max(0.1, 0.5 + 6 * d ** 1.5 * np.sqrt(pop) / 4 * (0.2 + tech_wave))),            # tech_hub_cities
            ("Enacted" if (strategy and y >= strategy_year + 4 and d > 0.4) else ("Draft" if strategy else "No policy")),  # ai_regulation_stage
        ])
        data.append([c.country, c.region, y, income_names[tier], gdp, pop, internet, speed, mobile, elec, rnd,
                     papers, patents, startups, vc, gov_ai, strategy, stem, ai_eng, uni_prog, salary, dcs, cloud,
                     gpu, super_c, infra, techx, fdi, english, literacy, urban, doing, regq, cpi, privacy,
                     enterprise, migration, opensrc, clip(score, 0, 100)])

cols = ["country","region","year","income_group","gdp_per_capita_usd","population_millions","internet_penetration_pct",
 "broadband_speed_mbps","mobile_subscriptions_per_100","electricity_access_pct","r_and_d_spend_pct_gdp",
 "ai_research_papers","ai_patents_filed","ai_startups_count","vc_funding_ai_musd","gov_ai_budget_musd",
 "has_national_ai_strategy","stem_graduates_per_100k","ai_engineers_per_100k","university_ai_programs",
 "avg_ai_salary_usd","data_centers_count","cloud_adoption_pct","gpu_compute_capacity_pflops","supercomputers_count",
 "digital_infrastructure_index","tech_exports_pct_gdp","foreign_tech_investment_musd","english_proficiency_index",
 "literacy_rate_pct","urbanization_pct","ease_of_doing_business_score","regulatory_quality_score",
 "corruption_perception_index","data_privacy_law_score","enterprise_ai_adoption_pct","ai_talent_migration_net",
 "open_source_ai_contributions","ai_growth_index"]
df = pd.DataFrame(data, columns=cols)
extra_cols = ['ai_job_postings_per_100k', 'online_ai_course_enrollment_idx', 'gov_digital_services_index', 'fiber_coverage_pct', 'five_g_coverage_pct', 'ai_ethics_policy_score', 'ai_research_citations', 'semiconductor_exports_musd', 'robots_per_10k_workers', 'ecommerce_pct_retail', 'fintech_adoption_pct', 'ai_adoption_healthcare_pct', 'ai_adoption_manufacturing_pct', 'ai_adoption_agriculture_pct', 'public_sector_ai_projects', 'cybersecurity_index', 'digital_skills_score', 'women_in_stem_pct', 'renewable_energy_pct_electricity', 'electricity_price_usd_kwh', 'internet_cost_pct_income', 'median_age', 'labor_productivity_growth_pct', 'ai_conferences_hosted', 'tech_hub_cities', 'ai_regulation_stage']
ex = pd.DataFrame(extra, columns=extra_cols)
numx = [c for c in extra_cols if c != 'ai_regulation_stage']
ex[numx] = ex[numx].astype(float).round(2)
for c in ['ai_research_citations','public_sector_ai_projects','ai_conferences_hosted','tech_hub_cities']: ex[c] = ex[c].astype(int)
df = pd.concat([df, ex], axis=1)
df.insert(0, "record_id", np.arange(1, len(df) + 1))

# round nicely
df = df.round({"gdp_per_capita_usd":0,"population_millions":2,"internet_penetration_pct":1,"broadband_speed_mbps":1,
 "mobile_subscriptions_per_100":1,"electricity_access_pct":1,"r_and_d_spend_pct_gdp":2,"vc_funding_ai_musd":2,
 "gov_ai_budget_musd":2,"stem_graduates_per_100k":1,"ai_engineers_per_100k":2,"avg_ai_salary_usd":0,"cloud_adoption_pct":1,
 "gpu_compute_capacity_pflops":2,"digital_infrastructure_index":1,"tech_exports_pct_gdp":2,"foreign_tech_investment_musd":2,
 "english_proficiency_index":1,"literacy_rate_pct":1,"urbanization_pct":1,"ease_of_doing_business_score":1,
 "regulatory_quality_score":2,"corruption_perception_index":1,"data_privacy_law_score":1,"enterprise_ai_adoption_pct":1,
 "ai_talent_migration_net":0,"ai_growth_index":2})
df["ai_talent_migration_net"] = df["ai_talent_migration_net"].astype(int)

# add ~2% missing values in some columns (practice for data cleaning)
for col in ["internet_penetration_pct","literacy_rate_pct","corruption_perception_index","avg_ai_salary_usd",
            "english_proficiency_index","cloud_adoption_pct","stem_graduates_per_100k","urbanization_pct"]:
    idx = rng.choice(df.index, size=int(0.02 * len(df)), replace=False)
    df.loc[idx, col] = np.nan

df['ai_growth_yoy_change'] = df.groupby('country')['ai_growth_index'].diff().round(2)
for col in ['digital_skills_score','fiber_coverage_pct','median_age','women_in_stem_pct']:
    idx = rng.choice(df.index, size=int(0.02 * len(df)), replace=False); df.loc[idx, col] = np.nan
df = df[[c for c in df.columns if c != 'ai_growth_index'] + ['ai_growth_index']]
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_PATH, index=False)
print(df.shape); print(df.isna().sum()[df.isna().sum()>0]); 
print(df["ai_growth_index"].describe().round(2))
print(df.groupby("year")["ai_growth_index"].mean().round(1).iloc[[0,5,10,15,20,24]])
num = df.select_dtypes("number").drop(columns="record_id")
print(num.corr()["ai_growth_index"].sort_values(ascending=False).round(2).head(8))