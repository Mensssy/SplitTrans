\subsection{GRU预测器}

GRU预测器用于建模同一层激活序列的时序演化关系。设第\(t\)步激活为
\(a_t\in\mathbb{R}^{d_{\mathrm{act}}}\)，预热长度为\(L\)。训练样本由完整激活序列构成。
训练时首先使用前\(L\)个真实激活更新隐状态，随后在每个时间步根据当前隐状态预测下一步激活，
并使用当前真实激活继续更新隐状态。

\begin{equation}
    L = 24
    \label{eq:gru_warmup_length}
\end{equation}

GRU预测器的训练目标为下一步激活预测：

\begin{equation}
    \hat{a}_t = P_{\mathrm{GRU}}(a_0,\ldots,a_{t-1})
    \label{eq:gru_prediction_target}
\end{equation}

对应损失函数为均方误差：

\begin{equation}
    \mathcal{L}_{\mathrm{GRU}}
    =
    \frac{1}{N}
    \sum_{t=L}^{T-1}
    \left\|
        \hat{a}_t-a_t
    \right\|_2^2
    \label{eq:gru_training_loss}
\end{equation}

\begin{table}[htbp]
    \centering
    \caption{GRU预测器训练与模型配置}\zihao{5}
    \setlength{\tabcolsep}{6pt}
    \resizebox{0.80\textwidth}{!}{
    \begin{tabular}{cc}
        \toprule
        \songtibf{配置项} & \songtibf{数值} \\
        \midrule
        训练输入形式 & 完整激活序列 \\
        预热长度 \(L\) & 24 \\
        预测目标 & 下一步真实激活 \\
        输入投影维度 & 2048 \\
        GRU隐藏维度 & 2048 \\
        GRU层数 & 1 \\
        Dropout & 0.1 \\
        Batch size & 32 \\
        Learning rate & \(5\times10^{-5}\) \\
        Weight decay & \(1\times10^{-4}\) \\
        Gradient clipping & 0.8 \\
        Optimizer & AdamW \\
        Loss & MSELoss \\
        \bottomrule
    \end{tabular}
    }
    \label{tab:gru_predictor_config}
\end{table}

GRU预测器由输入线性投影、单向GRU和输出线性投影组成。其结构伪代码如下：

\begin{lstlisting}[language=Python,caption={GRU预测器模型结构伪代码},label={lst:gru_predictor_model}]
Input: activation a_t in R[B, d_act]
Input: previous hidden state h_{t-1}

x_t = Linear_IN(a_t)              # R[B, d_model]
_, h_t = GRU(x_t, h_{t-1})        # h_t: R[num_layers, B, d_hidden]

pred_{t+1} = Linear_OUT(h_t[-1])  # R[B, d_act]

Output: pred_{t+1}, h_t
\end{lstlisting}

训练流程对应的伪代码如下：

\begin{lstlisting}[language=Python,caption={GRU预测器持续输入训练流程},label={lst:gru_predictor_training}]
Input: activation sequence A in R[B, T, d_act]

h = None
for t = 0, ..., L-1:
    x_t = Linear_IN(A[:, t, :])
    _, h = GRU(x_t, h)

loss = 0
for t = L, ..., T-1:
    pred_t = Linear_OUT(h[-1])
    loss += MSE(pred_t, A[:, t, :])

    x_t = Linear_IN(A[:, t, :])
    _, h = GRU(x_t, h)

Update parameters with AdamW(loss)
\end{lstlisting}

\subsection{Transformer预测器}

Transformer预测器同样用于预测某一层的下一步激活。Transformer预测器采用固定长度历史窗口作为训练输入。对于长度为\(L\)的历史激活窗口，
模型预测窗口之后的下一步激活：

\begin{equation}
    \hat{a}_{s+L}
    =
    P_{\mathrm{Trans}}
    \left(
        a_s,a_{s+1},\ldots,a_{s+L-1}
    \right)
    \label{eq:transformer_prediction_target}
\end{equation}

训练损失为：

\begin{equation}
    \mathcal{L}_{\mathrm{Trans}}
    =
    \frac{1}{M}
    \sum_s
    \left\|
        \hat{a}_{s+L}-a_{s+L}
    \right\|_2^2
    \label{eq:transformer_training_loss}
\end{equation}

\begin{table}[htbp]
    \centering
    \caption{Transformer预测器训练与模型配置}\zihao{5}
    \setlength{\tabcolsep}{6pt}
    \resizebox{0.80\textwidth}{!}{
    \begin{tabular}{cc}
        \toprule
        \songtibf{配置项} & \songtibf{数值} \\
        \midrule
        训练输入形式 & 固定长度激活窗口 \\
        窗口长度 \(L\) & 24 \\
        预测目标 & 下一步真实激活 \\
        Model dimension & 1024 \\
        Transformer层数 & 1 \\
        Attention heads & 8 \\
        Head dimension & 128 \\
        FFN dimension & 4096 \\
        Dropout & 0.1 \\
        最大KV cache长度 & 24 \\
        Batch size & 32 \\
        Learning rate & \(5\times10^{-5}\) \\
        Weight decay & \(1\times10^{-4}\) \\
        Gradient clipping & 0.8 \\
        Optimizer & AdamW \\
        Loss & MSELoss \\
        \bottomrule
    \end{tabular}
    }
    \label{tab:transformer_predictor_config}
\end{table}

Transformer预测器由输入线性投影、因果自注意力模块、前馈网络和输出线性投影组成。
注意力模块显式构造\(Q,K,V\)，并在训练时使用因果掩码；部署时可以逐步输入激活并维护KV cache。
该结构不使用额外的位置嵌入。

\begin{lstlisting}[language=Python,caption={Transformer预测器模型结构伪代码},label={lst:transformer_predictor_model}]
Input: window X in R[B, L, d_act]

H = Linear_IN(X)                  # R[B, L, d_model]

for each Transformer layer:
    Q = Linear_Q(H)
    K = Linear_K(H)
    V = Linear_V(H)

    S = Q @ transpose(K) / sqrt(d_head)
    S = S + causal_mask
    A = softmax(S)
    H_attn = Linear_O(A @ V)

    H = LayerNorm(H + Dropout(H_attn))

    H_ffn = Linear_2(
        Dropout(GELU(Linear_1(H)))
    )
    H = LayerNorm(H + Dropout(H_ffn))

z = H[:, -1, :]
pred = Linear_OUT(z)              # R[B, d_act]

Output: pred
\end{lstlisting}

Transformer预测器的训练流程如下：

\begin{lstlisting}[language=Python,caption={Transformer预测器固定窗口训练流程},label={lst:transformer_predictor_training}]
Input: activation sequence A in R[B, T, d_act]

loss = 0
for each valid start index s:
    X = A[:, s : s + L, :]
    target = A[:, s + L, :]

    pred = TransformerPredictor(X)
    loss += MSE(pred, target)

Update parameters with AdamW(loss)
\end{lstlisting}

部署时，Transformer预测器可以通过KV cache实现逐步输入。每次输入一个新的激活，
模型将该激活对应的\(K,V\)追加到每层cache中，并保留最近\(L\)个位置：

\begin{equation}
    K,V\in\mathbb{R}^{B\times H\times C\times d_h},
    \qquad
    C\leq L
    \label{eq:transformer_kv_cache_shape}
\end{equation}

其中\(H\)为注意力头数，\(C\)为当前cache长度，\(d_h\)为单头维度。

\begin{lstlisting}[language=Python,caption={Transformer预测器KV cache推理流程},label={lst:transformer_predictor_kv_cache}]
cache = empty

for each historical activation a_t:
    x_t = Linear_IN(a_t)

    for each Transformer layer:
        q_t = Linear_Q(x_t)
        k_t = Linear_K(x_t)
        v_t = Linear_V(x_t)

        append k_t, v_t to layer cache
        keep only latest L cached states

        x_t = CausalAttention(q_t, cached_K, cached_V)
        x_t = LayerNorm(x_t + residual)
        x_t = FFN block

pred_{t+1} = Linear_OUT(last_hidden)
\end{lstlisting}
