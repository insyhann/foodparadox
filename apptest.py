import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load files
df = pd.read_csv('kmeans_clustered.csv')
kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')
lr = joblib.load('linear_regression_model.pkl')
rf = joblib.load('random_forest_model.pkl')

cluster_colours = {
    'Low Waste, Low Insecurity': '#2ecc71',
    'Moderate Waste, Moderate Insecurity': '#FFDE34',
    'High Waste, High Insecurity': '#e74c3c',
    'High Waste, Low Insecurity': '#f39c12'
}

cluster_emoji = {
    'Low Waste, Low Insecurity': '🟢',
    'Moderate Waste, Moderate Insecurity': '🟡',
    'High Waste, High Insecurity': '🔴',
    'High Waste, Low Insecurity': '🟠'
}

income_labels = {
    1: 'Low Income',
    2: 'Low Middle Income',
    3: 'Upper Middle Income',
    4: 'High Income'
}

#sidebar
st.sidebar.title("Global Food Paradox 🌍")
st.sidebar.markdown("*Food Waste and Food Security Patterns Across Nations*")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate to: ", [
    "Overview",
    "Cluster Explorer",
    "Income Analysis",
    "Food Insecurity Predictor"
])

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data Sources: UNEP Food Waste Index 2021, "
    "UN Statistics Division, World Bank"
)

#overview 
if page == "Overview":
    st.title("The Global Food Paradox 🌍")
    st.write(""" 
    In 2019, **931 million tonnes** of food was wasted globally,
    yet in that same year, **25% of the world's population** suffered from food insecurity.
    This is what's known as the **Global Food Paradox** and what this dashboard will explore.
    """)
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Countries Analysed",
        f"{len(df)}"
    )
    col2.metric(
        "Avg Total Food Waste",
        f"{df['Total_Waste'].mean():.2f} kg/capita"
    )
    col3.metric(
        "Avg Food Insecurity Rate",
        f"{df['FIES_Value'].mean():.2f}%"
    )
    col4.metric(
        "Max Food Insecurity",
        f"{df['FIES_Value'].max():.2f}%"
    )
    st.markdown("---")

    #scatter plot
    st.subheader("Food Waste vs Food Insecurity by Country")
    st.caption("Each country is represented by its own point and its colour is determined by the cluster it falls under.")

    fig, ax = plt.subplots(figsize=(12, 6))

    for label, color in cluster_colours.items():
        mask = df['Cluster_Label'] == label
        ax.scatter(
            df[mask]['Total_Waste'],
            df[mask]['FIES_Value'],
            label=f"{cluster_emoji[label]} {label}",
            color=color,
            alpha=0.7,
            s=80,
            edgecolors='white',
            linewidth=0.5
        )

    ax.set_xlabel('Total Food Waste (kg/capita/year)', fontsize=11)
    ax.set_ylabel('Food Insecurity Rate (FIES %)', fontsize=11)
    ax.set_title(
        'The Food Paradox: Food Waste vs Food Insecurity',
        fontsize=13,
        fontweight='bold'
    )
    ax.legend(
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        fontsize=9
    )
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    st.subheader("Average Waste by Each Sector Globally")
    col1, col2 = st.columns(2)

    with col1: 
        sector_means = {
            'Household': df['Household estimate (kg/capita/year)'].mean(),
            'Food Service': df['Food service estimate (kg/capita/year)'].mean(),
            'Retail': df['Retail estimate (kg/capita/year)'].mean()
        }

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        bars = ax2.bar(
            sector_means.keys(),
            sector_means.values(),
            color=['#e74c3c', '#3498db', '#2ecc71'],
            edgecolor='white'
        )
        for bar, val in zip(bars, sector_means.values()):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{val:.2f}',
                ha='center', va='bottom', fontsize=9
            )
        ax2.set_ylabel('kg/capita/year')
        ax2.set_title('Average Waste by Sector')
        ax2.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    with col2:
        st.markdown("### Key Findings:")
        st.markdown(f"""
        - **Household waste** contributes the most with: **{df['Household estimate (kg/capita/year)'].mean():.2f} kg/capita/year**.
        - **Food service** contributes: **{df['Food service estimate (kg/capita/year)'].mean():.2f} kg/capita/year**.
        - **Retail** contributes the least with: **{df['Retail estimate (kg/capita/year)'].mean():.2f} kg/capita/year**.
        - The country with the highest total food waste: **{df.loc[df['Total_Waste'].idxmax(), 'Country']}** at **{df['Total_Waste'].max():.2f} kg/capita/year**.
        - The country with the lowest total food waste: **{df.loc[df['Total_Waste'].idxmin(), 'Country']}** at **{df['Total_Waste'].min():.2f} kg/capita/year**.
        """)

#cluster explorer
elif page == "Cluster Explorer":
    st.title("Country Cluster Profiles 🚨")
    st.markdown("Explore how K-Means clustering was used to group **217 countries** into 4 distinct clusters based on its food waste, food insecurity, and income level.")
    st.markdown("""
    The clusters are:
    - 🟢 Low Waste, Low Insecurity
    - 🟡 Moderate Waste, Moderate Insecurity
    - 🔴 High Waste, High Insecurity 
    - 🟠 High Waste Outliers
    """)
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    cols = [col1, col2, col3, col4]

    cluster_order = [
        'Low Waste, Low Insecurity',
        'Moderate Waste, Moderate Insecurity',
        'High Waste, High Insecurity',
        'High Waste, Low Insecurity'
    ]

    for col, label in zip(cols, cluster_order):
        count = len(df[df['Cluster_Label'] == label])
        emoji = cluster_emoji[label]
        col.metric(f"{emoji} {label}", f"{count} countries")

    #find a country's cluster
    st.markdown("---")
    st.subheader("Look Up a Specific Country")

    selected_country = st.selectbox(
        "Select a country:",
        options=sorted(df['Country'].tolist())
    )

    country_data = df[df['Country'] == selected_country].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Waste", f"{country_data['Total_Waste']:.1f} kg/capita")
    c2.metric("Food Insecurity", f"{country_data['FIES_Value']:.1f}%")
    c3.metric("Income Group", income_labels[country_data['Income_Score']])
    c4.metric(
        "Cluster",
        f"{cluster_emoji[country_data['Cluster_Label']]} "
        f"{country_data['Cluster_Label']}"
    )


    #explore clusters
    st.markdown("---")
    st.subheader("Explore The Countries In a Specific Cluster")
    selected_label = st.selectbox(
        "Select a cluster to explore: ",
        options=cluster_order,
        format_func=lambda x: f"{cluster_emoji[x]} {x}"
    )

    filtered = df[df['Cluster_Label'] == selected_label][[
        'Country',
        'Total_Waste',
        'Household estimate (kg/capita/year)',
        'Food service estimate (kg/capita/year)',
        'Retail estimate (kg/capita/year)',
        'FIES_Value',
        'Income_Score'
    ]].copy()

    filtered['Income_Group'] = filtered['Income_Score'].map(income_labels)
    filtered = filtered.drop(columns=['Income_Score'])
    filtered = filtered.rename(columns={
        'Total_Waste': 'Total Waste (kg)',
        'Household estimate (kg/capita/year)': 'Household (kg)',
        'Food service estimate (kg/capita/year)': 'Food Service (kg)',
        'Retail estimate (kg/capita/year)': 'Retail (kg)',
        'FIES_Value': 'Food Insecurity (%)'
    })
    filtered = filtered.sort_values(
        'Food Insecurity (%)', ascending=False
    ).reset_index(drop=True)

    st.dataframe(filtered, use_container_width=True)
    st.caption(f"{len(filtered)} countries in this cluster")


#income analysis
elif page == "Income Analysis":
    st.title("Income Analysis 📊")
    st.markdown("Examine how food waste patterns and good insecurity wates differ across countries based on their World Bank income group classification.")
    st.markdown("---")

    df['Income_Group'] = df['Income_Score'].map(income_labels)
    income_order = [
        'Low Income',
        'Low Middle Income',
        'Upper Middle Income',
        'High Income'
    ]
    income_colours = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Total Food Waste by Income Group")
        avg_waste = df.groupby('Income_Group')['Total_Waste'].mean()
        avg_waste = avg_waste.reindex(income_order)

        fig1, ax1 = plt.subplots(figsize=(7, 4))
        bars = ax1.bar(
            avg_waste.index,
            avg_waste.values,
            color=income_colours,
            edgecolor='white'
        )
        for bar, val in zip(bars, avg_waste.values):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{val:.2f}',
                ha='center', va='bottom', fontsize=9
            )
        ax1.set_ylabel('kg/capita/year')
        ax1.set_xticklabels(income_order, rotation=15, ha='right')
        ax1.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with col2:
        st.subheader("Average Food Insecurity by Income Group")
        avg_insecurity = df.groupby('Income_Group')['FIES_Value'].mean()
        avg_insecurity = avg_insecurity.reindex(income_order)

        fig2, ax2 = plt.subplots(figsize=(7, 4))
        bars2 = ax2.bar(
            avg_insecurity.index,
            avg_insecurity.values,
            color=income_colours,
            edgecolor='white'
        )
        for bar, val in zip(bars2, avg_insecurity.values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{val:.2f}%',
                ha='center', va='bottom', fontsize=9
            )
        ax2.set_ylabel('Food Insecurity Rate (%)')
        ax2.set_xticklabels(income_order, rotation=15, ha='right')
        ax2.grid(True, alpha=0.2, axis='y')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    st.markdown("---")

    st.subheader("Distribution of Food Insecurity by Income Group")

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    data_to_plot = [
        df[df['Income_Group'] == group]['FIES_Value'].dropna().values
        for group in income_order
    ]
    bp = ax3.boxplot(
        data_to_plot,
        labels=income_order,
        patch_artist=True,
        medianprops=dict(color='white', linewidth=2)
    )
    for patch, color in zip(bp['boxes'], income_colours):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax3.set_ylabel('Food Insecurity Rate (%)')
    ax3.set_title(
        'Food Insecurity Distribution by Income Group',
        fontweight='bold'
    )
    ax3.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

    st.markdown("---")

    st.subheader("Key Insights:")
    corr1 = df['Income_Score'].corr(df['FIES_Value'])
    st.info(f"The correlation between income group and food insecurity is **{corr1:.2f}**. This confirms that higher income is strongly correlated with lower food insecurity.")
    corr2 = df['Income_Score'].corr(df['Total_Waste'])
    st.info(f"The correlation between income group and total food waste on the other hand is **{corr2:.2f}**. This suggests that while there is a correlation where higher income groups tend to waste less, there are many other variables that are still at play.")

elif page == "Food Insecurity Predictor":
    st.title("Food Insecurity Predictor 🎯")
    st.markdown("Use our trained Linear Regression and Random Forest models to predict a country's food insecurity rate based on its food waste profile and income group.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1: 
        st.subheader("Food Waste Inputs")
        household = st.slider(
            "Household Waste (kg/capita/year)",
            min_value=0,
            max_value=300,
            value=100,
            step=1,
            help="Average household food waste per person per year."
        )

        foodservice = st.slider(
            "Food Service Waste (kg/capita/year)",
            min_value=0,
            max_value=300,
            value=100,
            step=1,
            help="Average food service food waste per person per year."
        )

        retail = st.slider(
            "Retail Waste (kg/capita/year)",
            min_value=0,
            max_value=300,
            value=100,
            step=1, 
            help="Average retail food waste per person per year."
        )

    with col2: 
        st.subheader("Economic Context")
        income = st.selectbox(
            "Income Group",
            options=[1, 2, 3, 4],
            format_func=lambda x: income_labels[x],
            help="World Bank GNI per capita income group classification. Low: 1, Low Middle: 2, Upper Middle: 3, High: 4."
        )

        st.markdown("---")

        totalwaste = household + foodservice + retail
        st.markdown("**Total Food Waste:**")
        st.metric(
            "Total Food Waste:",
            f"{totalwaste:.2f} kg/capita/year"
        )

        st.markdown("**Comparison To The Global Average:**")
        st.info(f"""
            - Household: {df['Household estimate (kg/capita/year)'].mean():.2f} kg/capita/year
            - Food Service: {df['Food service estimate (kg/capita/year)'].mean():.2f} kg/capita/year
            - Retail: {df['Retail estimate (kg/capita/year)'].mean():.2f} kg/capita/year
        """)

    st.markdown("---")

    if st.button("Predict Food Insecurity Rate 🎯", type="primary"):
        input_data = np.array([[
            household,
            foodservice,
            retail,
            income
        ]])

        #linear regression
        lr_pred = lr.predict(input_data)[0]
        lr_pred = max(0, min(100, lr_pred))

        #random forest
        tree_pred = [
            tree.predict(input_data)[0]
            for tree in rf.estimators_
        ]

        rf_mean = np.mean(tree_pred)
        rf_lower = np.percentile(tree_pred, 10)
        rf_upper = np.percentile(tree_pred, 90)
        rf_mean = max(0, min(100, rf_mean))
        rf_lower = max(0, min(100, rf_lower))
        rf_upper = max(0, min(100, rf_upper))

        st.subheader("Prediction Results")
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Linear Regression",
                f"{lr_pred:.2f}%",
                help="Single point prediction from linear regression model."
            )
        
        with col2:
            st.metric(
                "Random Forest",
                f"{rf_mean:.2f}%",
                delta=f"Range: {rf_lower:.1f}% — {rf_upper:.1f}%",
                help="Mean prediction with 80% confidence range from 100 trees."
            )

        st.markdown("---")

        st.subheader("Interpretation")
        avg_pred = (lr_pred + rf_mean) / 2

        if avg_pred < 10:
           st.success("🟢 **Low Food Insecurity**: This country's profile is consistent with a food secure nation.")

        elif avg_pred < 30: 
            st.warning("🟡 **Moderate Food Insecurity**: This country's profile suggests some food vulnerability.")

        elif avg_pred < 60: 
            st.error("🔴 **High Food Insecurity**: This country's profile indicates significant food insecurity. Urgent intervention around food access is recommended.")

        else: 
            st.error("🚨 **Critical Food Insecurity**: This country's profile is consistent with severely food insecure nations. Urgent intervention around food access is needed.")

        st.markdown("---")

        st.subheader("Countries with a Similar Profile")
        st.caption(f"Countries with a food insecurity rate similar to the predicted **{avg_pred:.2f}%**.")

        df['distance'] = abs(df['FIES_Value'] - avg_pred)
        similar = df.nsmallest(5, 'distance')[[
            'Country',
            'Total_Waste',
            'FIES_Value',
            'Cluster_Label'
        ]].rename(columns={
            'Total_Waste': 'Total Waste (kg)',
            'FIES_Value': 'Food Insecurity (%)',
            'Cluster_Label': 'Cluster'
        })
        similar = similar.reset_index(drop=True)
        st.dataframe(similar, use_container_width=True)
        df.drop(columns=['distance'], inplace=True)


