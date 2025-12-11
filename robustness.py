import numpy as np
import pandas as pd
import plotly.express as px

class RobustnessLab:
    """
    量化策略鲁棒性实验室 (Robustness Lab)
    负责对策略进行参数敏感性扫描 (Parameter Sensitivity Scan)
    """
    
    @staticmethod
    def run_sweep(df_raw, strategy_cls, engine_cls, window_range, threshold_range, progress_callback=None):
        """
        执行参数扫描
        :param df_raw: 原始行情数据
        :param strategy_cls: 策略类 (例如 HMMAdaptiveStrategy)
        :param engine_class: 回测引擎类
        :param window_range: 窗口期列表
        :param threshold_range: 阈值列表
        :param progress_callback: Streamlit 的进度条回调函数
        :return: (结果DataFrame, 热力图Figure)
        """
        results = []
        total_steps = len(window_range) * len(threshold_range)
        step = 0
        
        # 实例化回测引擎 (资金10万, 费率万2)
        engine = engine_cls(initial_capital=100000, transaction_cost=0.0002)
        
        for w in window_range:
            for t in threshold_range:
                # 动态实例化策略
                # 注意：这里假设策略类的 __init__ 接受 window_size 和 threshold 参数
                # 对于不接受 threshold 的策略 (如 Standard)，可能需要适配，这里主要针对 Adaptive 策略
                try:
                    strat = strategy_cls(window_size=w, threshold=t)
                except TypeError:
                    # 如果策略不接受 threshold (例如 Standard)，则只调整 window
                    strat = strategy_cls(window_size=w)
                
                # 生成信号
                df_sig = strat.generate_signals(df_raw)
                
                if 'Signal' in df_sig.columns:
                    # 运行回测
                    df_bt = engine.run(df_sig)
                    
                    # 计算夏普 (简化版)
                    ret = df_bt['Strategy_Ret']
                    if ret.std() > 0:
                        sharpe = (ret.mean() * 252) / (ret.std() * np.sqrt(252))
                    else:
                        sharpe = 0
                        
                    results.append({
                        'Window': w, 
                        'Threshold (bps)': t * 10000, # 转换为基点显示
                        'Sharpe': sharpe
                    })
                
                step += 1
                if progress_callback:
                    progress_callback(step / total_steps)
                    
        # 数据透视
        res_df = pd.DataFrame(results)
        heatmap_data = res_df.pivot(index='Window', columns='Threshold (bps)', values='Sharpe')
        
        # 绘制热力图
        fig = px.imshow(
            heatmap_data, 
            labels=dict(x="开仓阈值 (bps)", y="波动率窗口 (Days)", color="Sharpe Ratio"),
            x=heatmap_data.columns,
            y=heatmap_data.index,
            color_continuous_scale='Viridis',
            text_auto='.2f',
            title="Strategy Robustness Heatmap (Parameter Plateau)"
        )
        fig.update_layout(template="plotly_dark")
        
        return res_df, fig

    @staticmethod
    def check_stability(res_df):
        """检查是否处于参数高原 (Parameter Plateau)"""
        sharpes = res_df['Sharpe']
        avg_sharpe = sharpes.mean()
        std_sharpe = sharpes.std()
        
        # 变异系数 (CV)
        cv = std_sharpe / (abs(avg_sharpe) + 1e-6)
        
        assessment = ""
        if avg_sharpe > 1.0 and cv < 0.3:
            assessment = "✅ **优秀且稳健 (Excellent & Robust)**: 策略在广泛参数下均表现良好，是真正的'参数高原'。"
        elif avg_sharpe > 0.5 and cv < 0.5:
            assessment = "⚠️ **一般 (Average)**: 策略有效，但对参数变化较为敏感。"
        elif avg_sharpe < 0:
            assessment = "❌ **失效 (Failed)**: 大部分参数组合下亏损。"
        else:
            assessment = "🚨 **过拟合风险 (High Overfitting Risk)**: 夏普比率波动极大，可能是'参数孤岛'。"
            
        return avg_sharpe, cv, assessment