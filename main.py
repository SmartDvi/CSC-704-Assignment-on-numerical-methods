import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd


# main.py
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import numpy as np
import pandas as pd
from numerical_methods.newton_method import newton_method
from numerical_methods.nonlinear_system import solve_nonlinear_system
from numerical_methods.optimization import unconstrained_optimization
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Advanced Numerical Methods"

# App layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("Advanced Numerical Methods with Data Science Applications", 
                       className="text-center mb-4"), width=12)
    ]),
    
    dbc.Tabs([
        # Newton's Method Tab
        dbc.Tab([
            html.Br(),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Function Parameters"),
                        dbc.CardBody([
                            dbc.Label("Function f(x)"),
                            dbc.Input(id="newton-function", type="text", value="x**3 - 2*x - 5", 
                                     placeholder="e.g., x**3 - 2*x - 5"),
                            html.Br(),
                            dbc.Label("Derivative f'(x) (optional)"),
                            dbc.Input(id="newton-derivative", type="text", 
                                     placeholder="e.g., 3*x**2 - 2"),
                            html.Br(),
                            dbc.Label("Initial Guess"),
                            dbc.Input(id="newton-initial", type="number", value=2.0),
                            html.Br(),
                            dbc.Label("Tolerance"),
                            dbc.Input(id="newton-tolerance", type="number", value=1e-6),
                            html.Br(),
                            dbc.Label("Max Iterations"),
                            dbc.Input(id="newton-max-iter", type="number", value=100),
                            html.Br(),
                            dbc.Button("Run Newton's Method", id="newton-run", color="primary", className="mt-2")
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Results"),
                        dbc.CardBody([
                            html.Div(id="newton-results"),
                            dcc.Graph(id="newton-plot")
                        ])
                    ])
                ], width=8)
            ])
        ], label="Newton's Method"),
        
        # Nonlinear System Tab
        dbc.Tab([
            html.Br(),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("System of Equations"),
                        dbc.CardBody([
                            dbc.Label("Equation 1 (f1(x,y))"),
                            dbc.Input(id="sys-eq1", type="text", value="x**2 + y**2 - 4", 
                                     placeholder="e.g., x**2 + y**2 - 4"),
                            html.Br(),
                            dbc.Label("Equation 2 (f2(x,y))"),
                            dbc.Input(id="sys-eq2", type="text", value="x*y - 1", 
                                     placeholder="e.g., x*y - 1"),
                            html.Br(),
                            dbc.Label("Initial Guess (x0, y0)"),
                            dbc.Row([
                                dbc.Col(dbc.Input(id="sys-x0", type="number", value=1.0), width=6),
                                dbc.Col(dbc.Input(id="sys-y0", type="number", value=1.0), width=6)
                            ]),
                            html.Br(),
                            dbc.Label("Tolerance"),
                            dbc.Input(id="sys-tolerance", type="number", value=1e-6),
                            html.Br(),
                            dbc.Label("Max Iterations"),
                            dbc.Input(id="sys-max-iter", type="number", value=100),
                            html.Br(),
                            dbc.Button("Solve System", id="sys-run", color="primary", className="mt-2")
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Results"),
                        dbc.CardBody([
                            html.Div(id="sys-results"),
                            dcc.Graph(id="sys-plot")
                        ])
                    ])
                ], width=8)
            ])
        ], label="Nonlinear System"),
        
        # Unconstrained Optimization Tab
        dbc.Tab([
            html.Br(),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Optimization Parameters"),
                        dbc.CardBody([
                            dbc.Label("Function f(x) to minimize"),
                            dbc.Input(id="opt-function", type="text", value="x**4 - 4*x**3 + 2", 
                                     placeholder="e.g., x**4 - 4*x**3 + 2"),
                            html.Br(),
                            dbc.Label("Method"),
                            dcc.Dropdown(
                                id="opt-method",
                                options=[
                                    {'label': 'Gradient Descent', 'value': 'gradient_descent'},
                                    {'label': 'Newton-Raphson', 'value': 'newton'},
                                    {'label': 'BFGS', 'value': 'bfgs'}
                                ],
                                value='gradient_descent'
                            ),
                            html.Br(),
                            dbc.Label("Initial Guess"),
                            dbc.Input(id="opt-initial", type="number", value=0.0),
                            html.Br(),
                            dbc.Label("Learning Rate (for gradient descent)"),
                            dbc.Input(id="opt-lr", type="number", value=0.01),
                            html.Br(),
                            dbc.Label("Tolerance"),
                            dbc.Input(id="opt-tolerance", type="number", value=1e-6),
                            html.Br(),
                            dbc.Label("Max Iterations"),
                            dbc.Input(id="opt-max-iter", type="number", value=1000),
                            html.Br(),
                            dbc.Button("Run Optimization", id="opt-run", color="primary", className="mt-2")
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Results"),
                        dbc.CardBody([
                            html.Div(id="opt-results"),
                            dcc.Graph(id="opt-plot")
                        ])
                    ])
                ], width=8)
            ])
        ], label="Unconstrained Optimization"),
        
        # Data Science Application Tab
        dbc.Tab([
            html.Br(),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Data Science Application"),
                        dbc.CardBody([
                            html.P("This section demonstrates how these numerical methods can be applied to data science problems:"),
                            html.Ul([
                                html.Li("Newton's Method: Finding roots in logistic regression models"),
                                html.Li("Nonlinear Systems: Solving systems of equations in econometrics"),
                                html.Li("Optimization: Parameter tuning in machine learning models")
                            ]),
                            html.Br(),
                            dbc.Label("Select Example Dataset"),
                            dcc.Dropdown(
                                id="ds-dataset",
                                options=[
                                    {'label': 'Logistic Regression Example', 'value': 'logistic'},
                                    {'label': 'Polynomial Fitting', 'value': 'polynomial'},
                                    {'label': 'Energy Minimization', 'value': 'energy'}
                                ],
                                value='logistic'
                            ),
                            html.Br(),
                            dbc.Button("Run Data Science Example", id="ds-run", color="primary", className="mt-2")
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Data Science Results"),
                        dbc.CardBody([
                            html.Div(id="ds-results"),
                            dcc.Graph(id="ds-plot"),
                            html.Div(id="ds-analysis")
                        ])
                    ])
                ], width=8)
            ])
        ], label="Data Science Applications")
    ])
], fluid=True)

# Callbacks for Newton's Method
@app.callback(
    [Output("newton-results", "children"),
     Output("newton-plot", "figure")],
    [Input("newton-run", "n_clicks")],
    [State("newton-function", "value"),
     State("newton-derivative", "value"),
     State("newton-initial", "value"),
     State("newton-tolerance", "value"),
     State("newton-max-iter", "value")]
)
def run_newton(n_clicks, func_str, deriv_str, initial, tolerance, max_iter):
    if n_clicks is None:
        return "", go.Figure()
    
    try:
        # Create function objects from strings
        f = lambda x: eval(func_str)
        f_prime = lambda x: eval(deriv_str) if deriv_str else None
        
        # Run Newton's method
        root, iterations, history = newton_method(f, initial, f_prime, tolerance, max_iter)
        
        # Create results text
        results = html.Div([
            html.H4("Newton's Method Results"),
            html.P(f"Root found: {root:.6f}"),
            html.P(f"Iterations: {len(history)}"),
            html.P(f"Final function value: {f(root):.2e}"),
            html.H5("Iteration History:"),
            html.Table(
                [html.Tr([html.Th("Iteration"), html.Th("x"), html.Th("f(x)")])] +
                [html.Tr([html.Td(i), html.Td(f"{x:.6f}"), html.Td(f"{f(x):.2e}")]) 
                 for i, x in enumerate(history)]
            )
        ])
        
        # Create plot
        x_vals = np.linspace(min(history) - 1, max(history) + 1, 400)
        y_vals = [f(x) for x in x_vals]
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Function and Root", "Convergence"))
        
        # Function plot
        fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode='lines', name='f(x)'), row=1, col=1)
        fig.add_trace(go.Scatter(x=history, y=[f(x) for x in history], mode='markers', 
                                name='Iterations', marker=dict(color='red')), row=1, col=1)
        fig.add_trace(go.Scatter(x=[root], y=[f(root)], mode='markers', 
                                name='Root', marker=dict(color='green', size=10)), row=1, col=1)
        
        # Convergence plot
        errors = [abs(f(x)) for x in history]
        fig.add_trace(go.Scatter(x=list(range(len(errors))), y=errors, mode='lines+markers', 
                                name='Error'), row=1, col=2)
        fig.update_yaxes(type="log", row=1, col=2)
        fig.update_xaxes(title_text="Iteration", row=1, col=2)
        fig.update_yaxes(title_text="|f(x)|", row=1, col=2)
        
        fig.update_layout(height=400)
        
        return results, fig
        
    except Exception as e:
        return html.Div([html.P(f"Error: {str(e)}")]), go.Figure()

# Similar callbacks would be implemented for the other methods

if __name__ == "__main__":
    app.run(debug=True,port=6043)
