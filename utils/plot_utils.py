# utils/plot_utils.py
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

def create_convergence_plot(history, function):
    """
    Create a convergence plot for optimization methods.
    
    Parameters:
    history: list - History of parameter values
    function: callable - The objective function
    
    Returns:
    fig: plotly Figure object
    """
    iterations = list(range(len(history)))
    values = [function(x) for x in history]
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Parameter Value", "Function Value"))
    
    fig.add_trace(go.Scatter(x=iterations, y=history, mode='lines+markers', 
                            name='Parameter'), row=1, col=1)
    fig.add_trace(go.Scatter(x=iterations, y=values, mode='lines+markers', 
                            name='Function Value'), row=1, col=2)
    
    fig.update_xaxes(title_text="Iteration", row=1, col=1)
    fig.update_xaxes(title_text="Iteration", row=1, col=2)
    fig.update_yaxes(title_text="x", row=1, col=1)
    fig.update_yaxes(title_text="f(x)", row=1, col=2)
    
    return fig

def create_contour_plot(f, x_range, y_range, solutions=None):
    """
    Create a contour plot for 2D functions.
    
    Parameters:
    f: function - Function of two variables
    x_range: tuple - (x_min, x_max) range
    y_range: tuple - (y_min, y_max) range
    solutions: list - List of solution points to highlight
    
    Returns:
    fig: plotly Figure object
    """
    x = np.linspace(x_range[0], x_range[1], 100)
    y = np.linspace(y_range[0], y_range[1], 100)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    
    fig = go.Figure(data=go.Contour(x=x, y=y, z=Z, colorscale='Viridis'))
    
    if solutions:
        x_vals = [s[0] for s in solutions]
        y_vals = [s[1] for s in solutions]
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='markers+lines', 
                                name='Solution Path', marker=dict(color='red')))
    
    fig.update_layout(xaxis_title="x", yaxis_title="y")
    
    return fig