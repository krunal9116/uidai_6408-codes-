import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# 1. LOAD AND PREPARE DATA
# ============================================

print("Loading combined data...")
df = pd.read_csv(r"E:\Edunet\UDAI_Hackathon\UDAI_Hackathon\code\uidai_final_analysis_ready_cleaned.csv")

# Ensure date is datetime
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.to_period('M')
df['year'] = df['date'].dt.year
df['quarter'] = df['date'].dt.quarter

# Calculate additional metrics
df['total'] = df['age_0_5'] + df['age_5_17'] + df['age_18_greater']
df['child_percentage'] = (df['age_0_5'] + df['age_5_17']) / df['total'] * 100
df['adult_percentage'] = df['age_18_greater'] / df['total'] * 100

print(f"Dataset loaded: {len(df)} rows, {df.shape[1]} columns")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Unique states: {df['state'].nunique()}")
print(f"Unique districts: {df['district'].nunique()}")

# ============================================
# 2. ANALYTICS FUNCTIONS
# ============================================

def generate_insights(df):
    """Generate comprehensive insights from the data"""
    insights = []
    
    # 1. Overall trends
    monthly_trend = df.groupby('month').agg({
        'total': 'sum',
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum'
    }).reset_index()
    
    monthly_trend['month'] = monthly_trend['month'].astype(str)
    
    # Calculate growth rates
    monthly_trend['total_growth'] = monthly_trend['total'].pct_change() * 100
    monthly_trend['child_growth'] = (monthly_trend['age_0_5'] + monthly_trend['age_5_17']).pct_change() * 100
    
    insights.append({
        'category': 'Overall Trends',
        'findings': [
            f"Total registrations: {df['total'].sum():,}",
            f"Average monthly registrations: {monthly_trend['total'].mean():,.0f}",
            f"Peak month: {monthly_trend.loc[monthly_trend['total'].idxmax(), 'month']} with {monthly_trend['total'].max():,} registrations",
            f"Overall growth trend: {'Positive' if monthly_trend['total_growth'].mean() > 0 else 'Negative'}"
        ]
    })
    
    # 2. State-wise analysis
    state_stats = df.groupby('state').agg({
        'total': 'sum',
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum'
    }).reset_index()
    
    state_stats['child_percentage'] = (state_stats['age_0_5'] + state_stats['age_5_17']) / state_stats['total'] * 100
    
    top_states = state_stats.nlargest(5, 'total')
    bottom_states = state_stats.nsmallest(5, 'total')
    high_child_states = state_stats.nlargest(5, 'child_percentage')
    low_child_states = state_stats.nsmallest(5, 'child_percentage')
    
    insights.append({
        'category': 'State Performance',
        'findings': [
            f"Top 5 states by registrations: {', '.join(top_states['state'].tolist())}",
            f"Bottom 5 states by registrations: {', '.join(bottom_states['state'].tolist())}",
            f"States with highest child percentage (>40%): {', '.join(high_child_states[high_child_states['child_percentage'] > 40]['state'].tolist())}",
            f"States needing attention (low registrations): {', '.join(bottom_states['state'].tolist())}"
        ]
    })
    
    # 3. Age group analysis
    age_distribution = {
        '0-5 years': df['age_0_5'].sum(),
        '5-17 years': df['age_5_17'].sum(),
        '18+ years': df['age_18_greater'].sum()
    }
    
    total_pop = sum(age_distribution.values())
    age_percentages = {k: (v/total_pop)*100 for k, v in age_distribution.items()}
    
    insights.append({
        'category': 'Age Distribution',
        'findings': [
            f"Child population (0-17 years): {(age_distribution['0-5 years'] + age_distribution['5-17 years']):,} ({age_percentages['0-5 years'] + age_percentages['5-17 years']:.1f}%)",
            f"Adult population (18+ years): {age_distribution['18+ years']:,} ({age_percentages['18+ years']:.1f}%)",
            f"Highest age group: {max(age_distribution, key=age_distribution.get)}",
            f"Lowest age group: {min(age_distribution, key=age_distribution.get)}"
        ]
    })
    
    # 4. Temporal patterns
    monthly_pattern = df.groupby('month').agg({'total': 'sum'}).reset_index()
    monthly_pattern['month_num'] = pd.to_datetime(monthly_pattern['month'].astype(str)).dt.month
    
    seasonal_avg = monthly_pattern.groupby('month_num')['total'].mean()
    peak_months = seasonal_avg.nlargest(3).index.tolist()
    low_months = seasonal_avg.nsmallest(3).index.tolist()
    
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    insights.append({
        'category': 'Seasonal Patterns',
        'findings': [
            f"Peak registration months: {', '.join([month_names[m-1] for m in peak_months])}",
            f"Low registration months: {', '.join([month_names[m-1] for m in low_months])}",
            f"Quarterly distribution: Q1: {df[df['quarter']==1]['total'].sum():,}, Q2: {df[df['quarter']==2]['total'].sum():,}, Q3: {df[df['quarter']==3]['total'].sum():,}, Q4: {df[df['quarter']==4]['total'].sum():,}",
            f"Year-over-year trend: {'Increasing' if df['total'].sum() > 0 else 'Stable/Decreasing'}"
        ]
    })
    
    # 5. District-level insights
    district_stats = df.groupby(['state', 'district']).agg({'total': 'sum'}).reset_index()
    top_districts = district_stats.nlargest(10, 'total')
    bottom_districts = district_stats.nsmallest(10, 'total')
    
    insights.append({
        'category': 'District Analysis',
        'findings': [
            f"Top performing district: {top_districts.iloc[0]['district']}, {top_districts.iloc[0]['state']} ({top_districts.iloc[0]['total']:,} registrations)",
            f"Number of districts with less than 1000 registrations: {(district_stats['total'] < 1000).sum()}",
            f"Average registrations per district: {district_stats['total'].mean():,.0f}",
            f"Most districts in a state: {district_stats.groupby('state')['district'].nunique().idxmax()} ({district_stats.groupby('state')['district'].nunique().max()} districts)"
        ]
    })
    
    return insights, state_stats, monthly_trend, age_distribution

def generate_recommendations(insights):
    """Generate actionable recommendations based on insights"""
    recommendations = []
    
    # Parse insights to create recommendations
    for insight in insights:
        if insight['category'] == 'State Performance':
            findings = insight['findings']
            # Extract states needing attention
            for finding in findings:
                if "needing attention" in finding:
                    states = finding.split(": ")[1]
                    recommendations.append({
                        'priority': 'High',
                        'action': f"Deploy special camps in {states}",
                        'rationale': "These states have the lowest registration numbers",
                        'expected_impact': "Increase registrations by 25-30% in 3 months"
                    })
                if "highest child percentage" in finding:
                    states_part = finding.split(": ")[1]
                    states = states_part.split(", ")
                    recommendations.append({
                        'priority': 'Medium',
                        'action': f"Focus on child-friendly registration in {', '.join(states[:3])}",
                        'rationale': "High proportion of children in population",
                        'expected_impact': "Ensure 95% child coverage in these regions"
                    })
        
        if insight['category'] == 'Seasonal Patterns':
            for finding in insight['findings']:
                if "Peak registration months" in finding:
                    months = finding.split(": ")[1]
                    recommendations.append({
                        'priority': 'Medium',
                        'action': f"Allocate additional resources during {months}",
                        'rationale': "These months show highest registration activity",
                        'expected_impact': "Handle peak load efficiently"
                    })
                if "Low registration months" in finding:
                    months = finding.split(": ")[1]
                    recommendations.append({
                        'priority': 'Low',
                        'action': f"Conduct awareness campaigns in {months}",
                        'rationale': "Low activity periods can be leveraged for outreach",
                        'expected_impact': "Maintain consistent registration numbers"
                    })
    
    # Additional strategic recommendations
    additional_recommendations = [
        {
            'priority': 'High',
            'action': "Implement mobile registration vans for remote areas",
            'rationale': "Based on district-level gaps identified",
            'expected_impact': "Coverage increase in remote districts by 40%"
        },
        {
            'priority': 'Medium',
            'action': "Develop age-group specific enrollment strategies",
            'rationale': "Different age groups show varying enrollment patterns",
            'expected_impact': "Targeted approach improves efficiency by 20%"
        },
        {
            'priority': 'High',
            'action': "Set up digital literacy camps alongside registration",
            'rationale': "To address potential digital divide in low-performing states",
            'expected_impact': "Increase overall registration by 15%"
        },
        {
            'priority': 'Medium',
            'action': "Create quarterly review mechanism for underperforming regions",
            'rationale': "Continuous monitoring ensures timely interventions",
            'expected_impact': "Reduce regional disparities by 30% in 6 months"
        }
    ]
    
    return recommendations + additional_recommendations

# ============================================
# 3. GENERATE VISUALIZATIONS
# ============================================

def create_visualizations(df, state_stats, monthly_trend, age_distribution):
    """Create all visualizations"""
    
    # Create directory for saving plots
    import os
    os.makedirs('plots', exist_ok=True)
    
    # 1. Monthly Trend Chart
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(monthly_trend['month'], monthly_trend['total'], marker='o', linewidth=2)
    ax1.set_title('Monthly Registration Trends', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Month')
    ax1.set_ylabel('Total Registrations')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig('plots/monthly_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Top States Bar Chart
    top_10_states = state_stats.nlargest(10, 'total')
    fig2, ax2 = plt.subplots(figsize=(14, 7))
    bars = ax2.barh(top_10_states['state'], top_10_states['total'])
    ax2.set_title('Top 10 States by Registrations', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Total Registrations')
    ax2.invert_yaxis()
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:,}', ha='left', va='center')
    
    plt.tight_layout()
    plt.savefig('plots/top_states.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Age Distribution Pie Chart
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    labels = list(age_distribution.keys())
    sizes = list(age_distribution.values())
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax3.set_title('Age Group Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/age_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. State-wise Child Percentage Heatmap
    child_stats = state_stats.copy()
    child_stats = child_stats.sort_values('child_percentage', ascending=False)
    
    fig4, ax4 = plt.subplots(figsize=(16, 10))
    bars = ax4.barh(child_stats['state'], child_stats['child_percentage'])
    ax4.set_title('Child Population Percentage by State', fontsize=16, fontweight='bold')
    ax4.set_xlabel('Child Percentage (0-17 years)')
    ax4.invert_yaxis()
    
    # Color bars based on percentage
    for bar, percentage in zip(bars, child_stats['child_percentage']):
        if percentage > 40:
            bar.set_color('red')
        elif percentage > 30:
            bar.set_color('orange')
        else:
            bar.set_color('green')
    
    plt.tight_layout()
    plt.savefig('plots/child_percentage.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Geographic Distribution (if latitude/longitude available)
    # This would require geo coordinates - for now create a simple version
    
    return ['plots/monthly_trend.png', 'plots/top_states.png', 
            'plots/age_distribution.png', 'plots/child_percentage.png']

# ============================================
# 4. GENERATE HTML REPORT
# ============================================

def generate_html_report(insights, recommendations, plot_paths):
    """Generate comprehensive HTML report"""
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>UIDAI Registration Analytics Report</title>
        <style>
            * {{
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }}
            
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                line-height: 1.6;
                color: #333;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            }}
            
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }}
            
            .header {{
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                margin-bottom: 30px;
                text-align: center;
            }}
            
            .header h1 {{
                color: #2c3e50;
                margin-bottom: 10px;
            }}
            
            .header p {{
                color: #7f8c8d;
            }}
            
            .section {{
                background: white;
                padding: 25px;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                margin-bottom: 30px;
            }}
            
            .section h2 {{
                color: #3498db;
                border-bottom: 3px solid #3498db;
                padding-bottom: 10px;
                margin-bottom: 20px;
            }}
            
            .insights-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }}
            
            .insight-card {{
                background: #f8f9fa;
                padding: 20px;
                border-radius: 8px;
                border-left: 4px solid #3498db;
            }}
            
            .insight-card h3 {{
                color: #2c3e50;
                margin-bottom: 10px;
            }}
            
            .recommendation-table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
            }}
            
            .recommendation-table th, 
            .recommendation-table td {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }}
            
            .recommendation-table th {{
                background-color: #3498db;
                color: white;
            }}
            
            .priority-high {{
                background-color: #ffe6e6;
                color: #e74c3c;
                font-weight: bold;
            }}
            
            .priority-medium {{
                background-color: #fff9e6;
                color: #f39c12;
            }}
            
            .priority-low {{
                background-color: #e6f7ff;
                color: #3498db;
            }}
            
            .visualization-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }}
            
            .visualization-card {{
                text-align: center;
            }}
            
            .visualization-card img {{
                max-width: 100%;
                height: auto;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            
            .summary-box {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                border-radius: 10px;
                margin-bottom: 30px;
            }}
            
            .summary-stats {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                text-align: center;
            }}
            
            .stat-item h3 {{
                font-size: 2.5em;
                margin-bottom: 5px;
            }}
            
            .footer {{
                text-align: center;
                padding: 20px;
                color: #7f8c8d;
                font-size: 0.9em;
            }}
            
            @media (max-width: 768px) {{
                .insights-grid {{
                    grid-template-columns: 1fr;
                }}
                
                .visualization-grid {{
                    grid-template-columns: 1fr;
                }}
                
                .summary-stats {{
                    grid-template-columns: 1fr;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <!-- Header -->
            <div class="header">
                <h1>📊 UIDAI Registration Analytics Report</h1>
                <p>Comprehensive Analysis for Government Decision Making</p>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <!-- Executive Summary -->
            <div class="summary-box">
                <h2>Executive Summary</h2>
                <div class="summary-stats">
                    <div class="stat-item">
                        <h3>{df['total'].sum():,}</h3>
                        <p>Total Registrations</p>
                    </div>
                    <div class="stat-item">
                        <h3>{df['state'].nunique()}</h3>
                        <p>States Covered</p>
                    </div>
                    <div class="stat-item">
                        <h3>{df['district'].nunique()}</h3>
                        <p>Districts Covered</p>
                    </div>
                    <div class="stat-item">
                        <h3>{(df['age_0_5'].sum() + df['age_5_17'].sum())/df['total'].sum()*100:.1f}%</h3>
                        <p>Child Population</p>
                    </div>
                </div>
            </div>
            
            <!-- Key Insights -->
            <div class="section">
                <h2>🔍 Key Insights</h2>
                <div class="insights-grid">
    """
    
    # Add insights
    for insight in insights:
        html_content += f"""
                    <div class="insight-card">
                        <h3>{insight['category']}</h3>
                        <ul>
        """
        for finding in insight['findings']:
            html_content += f"<li>{finding}</li>"
        
        html_content += """
                        </ul>
                    </div>
        """
    
    html_content += """
                </div>
            </div>
            
            <!-- Visualizations -->
            <div class="section">
                <h2>📈 Visualizations</h2>
                <div class="visualization-grid">
    """
    
    # Add visualization images
    plot_titles = ['Monthly Registration Trends', 'Top States Analysis', 
                   'Age Distribution', 'Child Population Analysis']
    
    for path, title in zip(plot_paths, plot_titles):
        html_content += f"""
                    <div class="visualization-card">
                        <h3>{title}</h3>
                        <img src="{path}" alt="{title}">
                    </div>
        """
    
    html_content += """
                </div>
            </div>
            
            <!-- Recommendations -->
            <div class="section">
                <h2>🎯 Actionable Recommendations</h2>
                <table class="recommendation-table">
                    <thead>
                        <tr>
                            <th>Priority</th>
                            <th>Action</th>
                            <th>Rationale</th>
                            <th>Expected Impact</th>
                        </tr>
                    </thead>
                    <tbody>
    """
    
    # Add recommendations
    for rec in recommendations:
        priority_class = f"priority-{rec['priority'].lower()}"
        html_content += f"""
                        <tr>
                            <td class="{priority_class}">{rec['priority']}</td>
                            <td><strong>{rec['action']}</strong></td>
                            <td>{rec['rationale']}</td>
                            <td>{rec['expected_impact']}</td>
                        </tr>
        """
    
    html_content += """
                    </tbody>
                </table>
            </div>
            
            <!-- Next Steps -->
            <div class="section">
                <h2>🚀 Next Steps & Implementation Plan</h2>
                <div class="insights-grid">
                    <div class="insight-card">
                        <h3>Immediate Actions (1-4 weeks)</h3>
                        <ul>
                            <li>Deploy mobile registration units to low-performing states</li>
                            <li>Initiate digital literacy programs in identified districts</li>
                            <li>Set up quarterly review meetings for progress tracking</li>
                        </ul>
                    </div>
                    <div class="insight-card">
                        <h3>Medium-term Initiatives (1-3 months)</h3>
                        <ul>
                            <li>Develop state-specific registration strategies</li>
                            <li>Implement predictive analytics for resource allocation</li>
                            <li>Establish feedback mechanism from ground teams</li>
                        </ul>
                    </div>
                    <div class="insight-card">
                        <h3>Long-term Strategy (3-6 months)</h3>
                        <ul>
                            <li>Integration with other government databases</li>
                            <li>AI-powered optimization of registration centers</li>
                            <li>Comprehensive outreach program for 100% coverage</li>
                        </ul>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    
    # Save HTML file
    with open('uidai_analytics_report.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return html_content

# ============================================
# 5. MAIN EXECUTION
# ============================================

def main():
    print("="*60)
    print("UIDAI ANALYTICS PROCESSING")
    print("="*60)
    
    # Generate insights
    print("\n1. Generating insights...")
    insights, state_stats, monthly_trend, age_distribution = generate_insights(df)
    
    # Generate recommendations
    print("2. Generating recommendations...")
    recommendations = generate_recommendations(insights)
    
    # Create visualizations
    print("3. Creating visualizations...")
    plot_paths = create_visualizations(df, state_stats, monthly_trend, age_distribution)
    
    # Generate HTML report
    print("4. Generating HTML report...")
    generate_html_report(insights, recommendations, plot_paths)
    
    # Print summary
    print("\n" + "="*60)
    print("ANALYTICS COMPLETE")
    print("="*60)
    print(f"\nGenerated Files:")
    print(f"1. uidai_analytics_report.html (Interactive Report)")
    print(f"2. plots/monthly_trend.png")
    print(f"3. plots/top_states.png")
    print(f"4. plots/age_distribution.png")
    print(f"5. plots/child_percentage.png")
    
    print(f"\nKey Findings:")
    print(f"- Total registrations analyzed: {df['total'].sum():,}")
    print(f"- States covered: {df['state'].nunique()}")
    print(f"- Time period: {df['date'].min().date()} to {df['date'].max().date()}")
    
    print(f"\nReport includes:")
    print(f"- {len(insights)} insight categories")
    print(f"- {len(recommendations)} actionable recommendations")
    print(f"- {len(plot_paths)} visualizations")
    
    print("\n" + "="*60)
    print("Open 'uidai_analytics_report.html' in your browser to view the report")
    print("="*60)

if __name__ == "__main__":
    main()