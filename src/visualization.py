import matplotlib.pyplot as plt

def plot_navs(navs_df):
    """Plot normalized portfolio NAVs for comparison."""
    (navs_df / navs_df.iloc[0]).plot(figsize=(10,6), title="Portfolio NAV Comparison")
    plt.tight_layout()
    plt.show()
    