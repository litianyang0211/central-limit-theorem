import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
import plotly.subplots as sp
import numpy as np
import scipy.stats as stats

app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Central Limit Theorem (CLT) 交互式可视化", style={'text-align': 'center'}),

    html.Div([
        html.Div([
            html.Label("选择分布："),
            dcc.Dropdown(
                id='dist-dropdown',
                options=[
                    {'label': 'Discrete Uniform', 'value': 'discrete_uniform'},
                    {'label': 'Continuous Uniform', 'value': 'continuous_uniform'},
                    {'label': 'Binomial', 'value': 'binomial'},
                    {'label': 'Poisson', 'value': 'poisson'},
                    {'label': 'Geometric', 'value': 'geometric'},
                    {'label': 'Exponential', 'value': 'exponential'},
                    {'label': 'Normal', 'value': 'normal'}
                ],
                value='discrete_uniform',
                style={'width': '100%', 'margin-bottom': '10px'}
            ),
        ], style={'width': '48%', 'display': 'inline-block'}),

        html.Div([
            html.Label("样本大小 (n):"),
            dcc.Slider(
                id='sample-size-slider',
                min=1,
                max=100,
                value=30,
                marks={i: str(i) for i in range(0, 101, 20)},
                tooltip={"placement": "bottom", "always_visible": True},
                style={'width': '100%'}
            ),
        ], style={'width': '48%', 'float': 'right', 'display': 'inline-block'})
    ], style={'width': '100%', 'margin-bottom': '20px'}),

    html.Div(id='parameter-controls', style={'width': '100%', 'margin-bottom': '20px'}),

    dcc.Graph(id='clt-graph'),
])

def get_parameter_controls(dist_type):
    if dist_type == 'discrete_uniform':
        return html.Div([
            html.Label("Min（最小值）:"),
            dcc.Slider(
                id='param-low',
                min=1, max=10, value=1, marks={i: str(i) for i in range(1, 11)}, tooltip={"always_visible": True},
                step=1
            ),
            html.Label("Max（最大值）:"),
            dcc.Slider(
                id='param-high',
                min=2, max=20, value=6, marks={i: str(i) for i in range(2, 21)}, tooltip={"always_visible": True},
                step=1
            ),
        ])
    elif dist_type == 'continuous_uniform':
        return html.Div([
            html.Label("Min（最小值）:"),
            dcc.Slider(
                id='param-low', min=0.0, max=5.0, value=0.0, marks={i/2: f'{i/2:.1f}' for i in range(0, 11, 2)}, tooltip={"always_visible": True}, step=0.1
            ),
            html.Label("Max（最大值）:"),
            dcc.Slider(
                id='param-high', min=0.1, max=10.0, value=1.0, marks={i/2: f'{i/2:.1f}' for i in range(1, 11, 2)}, tooltip={"always_visible": True}, step=0.1
            ),
        ])
    elif dist_type == 'binomial':
        return html.Div([
            html.Label("n:"),
            dcc.Slider(id='param-n', min=1, max=50, value=10, marks={i: str(i) for i in range(0, 51, 10)}, tooltip={"always_visible": True}, step=1),
            html.Label("p:"),
            dcc.Slider(id='param-p', min=0.0, max=1.0, value=0.5, marks={i/10: f'{i/10:.1f}' for i in range(0, 11, 2)}, tooltip={"always_visible": True}, step=0.01)
        ])
    elif dist_type == 'poisson':
        return html.Div([
            html.Label("λ:"),
            dcc.Slider(id='param-lambda', min=1, max=20, value=5, marks={i: str(i) for i in range(0, 21, 5)}, tooltip={"always_visible": True}, step=1)
        ])
    elif dist_type == 'geometric':
        return html.Div([
            html.Label("p:"),
            dcc.Slider(id='param-p', min=0.0, max=1.0, value=0.5, marks={i/10: f'{i/10:.1f}' for i in range(0, 11, 2)}, tooltip={"always_visible": True}, step=0.01)
        ])
    elif dist_type == 'exponential':
        return html.Div([
            html.Label("λ:"),
            dcc.Slider(id='param-lambda', min=0.1, max=5.0, value=1.0, marks={i/2: f'{i/2:.1f}' for i in range(1, 11, 2)}, tooltip={"always_visible": True}, step=0.1)
        ])
    elif dist_type == 'normal':
        return html.Div([
            html.Label("均值:"),
            dcc.Slider(id='param-mean', min=-10, max=10, value=0, marks={i: str(i) for i in range(-10, 11, 5)}, tooltip={"always_visible": True}, step=0.1),
            html.Label("标准差:"),
            dcc.Slider(id='param-std', min=0.1, max=5.0, value=1.0, marks={i/2: f'{i/2:.1f}' for i in range(1, 11, 2)}, tooltip={"always_visible": True}, step=0.1)
        ])
    else:
        return html.Div()

def get_distribution_data(dist_type, **params):
    if dist_type == 'discrete_uniform':
        low, high = params.get('low', 1), params.get('high', 6)
        x = np.arange(low, high + 1)
        prob = np.ones_like(x, dtype=float) / len(x)
        return x, prob
    elif dist_type == 'continuous_uniform':
        low, high = params.get('low', 0.0), params.get('high', 1.0)
        x = np.linspace(low, high, 1000)
        prob = stats.uniform.pdf(x, loc=low, scale=high - low)
        return x, prob
    elif dist_type == 'binomial':
        n, p = params.get('n', 10), params.get('p', 0.5)
        x = np.arange(0, n + 1)
        prob = stats.binom.pmf(x, n, p)
        return x, prob
    elif dist_type == 'poisson':
        lam = params.get('lambda', 5)
        x = np.arange(0, 2 * int(lam) + 1)
        prob = stats.poisson.pmf(x, lam)
        prob = prob / np.sum(prob)
        return x, prob
    elif dist_type == 'geometric':
        p = params.get('p', 0.5)
        x = np.arange(1, 21)
        prob = stats.geom.pmf(x, p)
        prob = prob / np.sum(prob)
        return x, prob
    elif dist_type == 'exponential':
        lam = params.get('lambda', 1.0)
        x = np.linspace(0, 10, 1000)
        prob = stats.expon.pdf(x, scale=1 / lam)
        return x, prob
    elif dist_type == 'normal':
        mean, std = params.get('mean', 0), params.get('std', 1)
        x = np.linspace(mean - 4*std, mean + 4*std, 1000)
        prob = stats.norm.pdf(x, loc=mean, scale=std)
        return x, prob
    else:
        raise ValueError(f"Unsupported distribution: {dist_type}")

@app.callback(
    Output('parameter-controls', 'children'),
    [Input('dist-dropdown', 'value')]
)
def update_parameter_controls(dist_type):
    return get_parameter_controls(dist_type)

@app.callback(
    Output('clt-graph', 'figure'),
    [
        Input('dist-dropdown', 'value'),
        Input('sample-size-slider', 'value'),
        Input('param-low', 'value'),
        Input('param-high', 'value'),
        Input('param-n', 'value'),
        Input('param-p', 'value'),
        Input('param-lambda', 'value'),
        Input('param-mean', 'value'),
        Input('param-std', 'value')
    ]
)
def update_graph(dist_type, sample_size, param_low, param_high, param_n, param_p, param_lambda, param_mean, param_std):
    params = {}
    if dist_type == 'discrete_uniform':
        params['low'] = param_low
        params['high'] = param_high
    elif dist_type == 'continuous_uniform':
        params['low'] = param_low
        params['high'] = param_high
    elif dist_type == 'binomial':
        params['n'] = param_n
        params['p'] = param_p
    elif dist_type == 'poisson':
        params['lambda'] = param_lambda
    elif dist_type == 'geometric':
        params['p'] = param_p
    elif dist_type == 'exponential':
        params['lambda'] = param_lambda
    elif dist_type == 'normal':
        params['mean'] = param_mean
        params['std'] = param_std

    x, prob = get_distribution_data(dist_type, **params)

    num_samples = 10_000
    sample_means = []
    for _ in range(num_samples):
        if dist_type in ['discrete_uniform', 'binomial', 'poisson', 'geometric']:
            sample = np.random.choice(x, size=sample_size, p=prob)
        elif dist_type == 'continuous_uniform':
            a, b = params.get('low', 0.0), params.get('high', 1.0)
            sample = np.random.uniform(a, b, size=sample_size)
        elif dist_type == 'exponential':
            lam = params.get('lambda', 1.0)
            sample = np.random.exponential(scale=1/lam, size=sample_size)
        elif dist_type == 'normal':
            mean, std = params.get('mean', 0), params.get('std', 1)
            sample = np.random.normal(loc=mean, scale=std, size=sample_size)
        else:
            raise ValueError(f"Unsupported sampling for {dist_type}")
        sample_means.append(np.mean(sample))

    fig = sp.make_subplots(rows=1, cols=2, subplot_titles=('原始分布', '样本均值分布'))

    if dist_type in ['discrete_uniform', 'binomial', 'poisson', 'geometric']:
        fig.add_trace(go.Bar(x=x, y=prob, name='Probability', marker_color='skyblue'), row=1, col=1)
    elif dist_type in ['continuous_uniform', 'exponential', 'normal']:
        fig.add_trace(go.Scatter(x=x, y=prob, mode='lines', name='PDF', line=dict(color='blue')), row=1, col=1)
    else:
        raise ValueError(f"Unsupported plot type for {dist_type}")

    fig.add_trace(go.Histogram(x=sample_means, nbinsx=30, histnorm='probability density', name='Sample Means', marker_color='salmon', opacity=0.7), row=1, col=2)
    mu = np.mean(sample_means)
    sigma = np.std(sample_means)
    se = sigma / np.sqrt(sample_size)
    x_norm = np.linspace(min(sample_means), max(sample_means), 1000)
    norm_pdf = stats.norm.pdf(x_norm, loc=mu, scale=se)
    fig.add_trace(go.Scatter(x=x_norm, y=norm_pdf, mode='lines', name='Normal Fit', line=dict(color='black', width=2)), row=1, col=2)

    fig.update_layout(height=500, showlegend=True, title_text=f"CLT 可视化：{dist_type.replace('_', ' ').title()} (n={sample_size})")
    fig.update_xaxes(title_text="Value", row=1, col=1)
    fig.update_yaxes(title_text="Probability", row=1, col=1)
    fig.update_xaxes(title_text="Sample Mean", row=1, col=2)
    fig.update_yaxes(title_text="Density", row=1, col=2)

    return fig

# === 本地调试 ===
# if __name__ == '__main__':
#     app.run_server(debug=True)