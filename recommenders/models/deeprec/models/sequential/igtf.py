import math
import numpy as np
import tensorflow as tf
from recommenders.models.deeprec.models.sequential.sequential_base_model import (
    SequentialBaseModel,
)

__all__ = ["IGTF"]


class IGTF(SequentialBaseModel):

    def __init__(self, hparams, iterator_creator, graph=None, seed=None):
        from recommenders.models.deeprec.configuration import validate_parameters

        validate_parameters(hparams.values(), runtime=True)
        super().__init__(hparams, iterator_creator, graph=graph, seed=seed)

    def _build_graph(self):
        hp = self.hparams
        self.keep_prob_train = np.ones(len(hp.layer_sizes))
        self.keep_prob_test = np.ones(len(hp.layer_sizes))
        with tf.compat.v1.variable_scope("sequential") as self.sequential_scope:
            self._build_embedding()
            self._lookup_from_embedding()
            pref_input, fat_logit = self._build_seq_graph()
            logit = self._fcn_net(pref_input, hp.layer_sizes, scope="interest_fcn")
            self.dp_scan_f_views = self._fcn_views(
                [pref_input] + self.dp_scan_views, "interest_fcn"
            )
            self.dp_f = logit
            w = tf.nn.sigmoid(
                tf.compat.v1.get_variable("fat_w_log", initializer=tf.constant([0.0]))
            )
            self.dp_fat_w = w
            gate = tf.nn.sigmoid(logit)
            self.dp_gate = gate
            logit = logit * (1.0 - gate * w * tf.nn.sigmoid(fat_logit))
            self._add_norm()
            return logit

    def _get_loss(self):
        """Pointwise BCE, regularization and paired scan-view hinge constraints."""
        loss = super()._get_loss()
        f0, f1, f2 = [f[:, 0] for f in self.dp_scan_f_views]
        el = self.dp_scan_elig
        count = tf.reduce_sum(el) + 1e-08
        self.dp_scan_fat_loss = (
            tf.reduce_sum(el * tf.nn.relu(f1 - f0 + self.hparams.dp_scan_aug_margin))
            / count
        )
        self.dp_scan_rec_loss = tf.reduce_sum(el * tf.nn.relu(f1 - f2)) / count
        self.loss = loss + self.hparams.dp_scan_aug_w * (
            self.dp_scan_fat_loss + self.dp_scan_rec_loss
        )
        return self.loss

    def _compute_data_loss(self):
        return tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(
                logits=tf.reshape(self.logit, [-1]),
                labels=tf.reshape(self.iterator.labels, [-1]),
            )
        )

    @staticmethod
    def _rate_init(halflives):
        return [math.log(math.log(2.0) / h) for h in halflives]

    def _relevance_kernel(self, P):
        """Joint normalized item/category difference kernel, with 2P heads."""
        r = 8
        hist = tf.concat([self.item_history_embedding, self.cate_history_embedding], -1)
        diff = (
            tf.nn.l2_normalize(hist, -1)
            - tf.nn.l2_normalize(self.target_item_embedding, -1)[:, None, :]
        )
        proj = tf.keras.layers.Dense(
            2 * P * r,
            use_bias=False,
            kernel_initializer="glorot_uniform",
            name="kernel_joint",
        )(diff)
        proj = tf.reshape(proj, [-1, tf.shape(hist)[1], 2 * P, r])
        return tf.exp(-tf.reduce_sum(tf.square(proj), -1))

    def _build_seq_graph(self):
        hp = self.hparams
        P, R, M = (hp.dp_kernel_heads, hp.dp_rel_dim, hp.dp_scales)
        mask = tf.cast(self.iterator.mask, tf.float32)
        T = tf.shape(mask)[1]
        Tn = mask.get_shape().as_list()[1]
        target = self.target_item_embedding
        h = tf.concat([self.item_history_embedding, self.cate_history_embedding], -1)
        with tf.compat.v1.variable_scope("IGTF", initializer=self.initializer):
            tts = tf.maximum(self.iterator.time_to_now_sec, 0.0)
            prev = tf.pad(tts[:, :-1], [[0, 0], [1, 0]])
            prev_m = tf.pad(mask[:, :-1], [[0, 0], [1, 0]])
            gap = tf.maximum(prev - tts, 0.0) * prev_m * mask
            lt = tf.math.log1p(tts / 60.0)
            lg = tf.math.log1p(gap / 60.0)
            time_feat = tf.stack([lt, lg], -1) / 5.0
            k = self._relevance_kernel(P)
            a = tf.nn.softplus(
                tf.compat.v1.get_variable(
                    "rho_mono",
                    shape=[2 * P, R],
                    initializer=tf.random_normal_initializer(-1.0, 0.3),
                )
            )
            rho = tf.einsum("btp,pr->btr", k, a) * mask[..., None]
            rho_hab = rho
            hab_init = [60.0 * 5.0**m for m in range(M)]
            lam = tf.exp(
                tf.compat.v1.get_variable(
                    "hab_log_rate_no_reg",
                    initializer=tf.constant(
                        [self._rate_init(hab_init)] * R, tf.float32
                    ),
                )
            )
            gain_layer = tf.keras.layers.Dense(
                R * M, kernel_initializer="zeros", name="hab_gain"
            )

            def hawkes(rho_v, gap_v, lg_v):
                """Time-aware fatigue recurrence over the observed history."""
                H = tf.zeros([tf.shape(mask)[0], R, M])
                pre_l = []
                for j in range(Tn):
                    m_j = mask[:, j][:, None, None]
                    Ht = H * tf.exp(-lam[None] * gap_v[:, j][:, None, None])
                    pre_l.append(Ht)
                    g = tf.sigmoid(
                        gain_layer(
                            tf.concat(
                                [
                                    tf.reshape(tf.math.log1p(Ht), [-1, R * M]),
                                    lg_v[:, j][:, None],
                                ],
                                -1,
                            )
                        )
                    )
                    Hn = Ht + rho_v[:, j][:, :, None] * tf.reshape(g, [-1, R, M]) * 2.0
                    H = H + m_j * (Hn - H)
                return (tf.stack(pre_l, 1), H)

            pre, H = hawkes(rho_hab, gap, lg)
            tau_last = tf.reduce_min(tts + (1.0 - mask) * 10000000000.0, 1)
            tau_last = tf.minimum(tau_last, 1000000000.0)
            tau_eff = tau_last
            Phi = H * tf.exp(-lam[None] * tau_eff[:, None, None])
            sen_init = [3600.0 * 4.0**m for m in range(M)]
            mu = tf.exp(
                tf.compat.v1.get_variable(
                    "sen_log_rate_no_reg",
                    initializer=tf.constant(
                        [self._rate_init(sen_init)] * R, tf.float32
                    ),
                )
            )
            decay = tf.exp(-mu[None, None] * tts[:, :, None, None])
            rho_eff = rho
            eta = tf.nn.softplus(
                tf.compat.v1.get_variable(
                    "hab_efficacy", initializer=tf.constant([[-1.0] * M] * R)
                )
            )
            efficacy = tf.exp(-tf.reduce_sum(eta[None, None] * tf.math.log1p(pre), -1))
            rho_eff = rho * efficacy
            self.dp_efficacy = efficacy
            intensity = tf.reduce_sum(rho_eff[..., None] * decay, 1)
            intensity = tf.reshape(tf.math.log1p(intensity), [-1, R * M])
            scan_repr = self._tscan(mask, tts, gap, time_feat)
            self.dp_scan_repr = scan_repr
            tok_feats = [h, time_feat]
            tokens = tf.concat(tok_feats, -1)
            omega = tf.nn.softplus(
                tf.compat.v1.get_variable(
                    "couple_w", initializer=tf.constant([-2.0] * (R * M))
                )
            )
            kappa = tf.nn.softplus(
                tf.compat.v1.get_variable(
                    "couple_head", initializer=tf.constant([0.0] * hp.att_heads)
                )
            )
            hab_j = tf.einsum(
                "btx,x->bt", tf.reshape(tf.math.log1p(pre), [-1, T, R * M]), omega
            )
            att_bias = -kappa[None, :, None] * hab_j[:, None, :]
            mha_ly = {}
            att_repr = self._target_mha(
                target, tokens, self.iterator.mask, att_bias, layers=mha_ly
            )
            parts = [att_repr]
            d = hp.short_dim
            hg_v_l = tf.keras.layers.Dense(d, activation="tanh", name="hg_value")
            hg_w_l = tf.keras.layers.Dense(
                d, bias_initializer=tf.constant_initializer(-2.0), name="hg_write"
            )
            v_seq = hg_v_l(tf.concat([h, time_feat], -1))
            g_in = [time_feat]
            g_in.insert(0, tf.reshape(tf.math.log1p(pre), [-1, T, R * M]))
            u_seq = tf.sigmoid(hg_w_l(tf.concat(g_in, -1))) * mask[..., None]
            z = tf.reduce_sum(v_seq * mask[..., None], 1) / (
                tf.reduce_sum(mask, 1, keepdims=True) + 1e-08
            )
            w = hp.dp_hg_window
            seq_len = tf.reduce_sum(tf.cast(self.iterator.mask, tf.int32), 1)
            idx = seq_len[:, None] + tf.range(-w, 0, dtype=tf.int32)[None, :]
            win_m = tf.cast(idx >= 0, tf.float32)
            win_v = tf.gather(v_seq, tf.maximum(idx, 0), axis=1, batch_dims=1)
            win_u = (
                tf.gather(u_seq, tf.maximum(idx, 0), axis=1, batch_dims=1)
                * win_m[..., None]
            )
            for j in range(w):
                z = z + win_u[:, j] * (win_v[:, j] - z)
            self.dp_hg_write = u_seq
            parts.append(z)
            parts.append(scan_repr)
            pref_input = tf.concat(parts, -1)
            n_scan = int(scan_repr.get_shape()[-1])
            base = pref_input[:, :-n_scan]
            self.dp_scan_views = [
                tf.concat([base, v], -1) for v in self._tscan_aug_views(mask, tts, gap)
            ]
            fat_hidden_l = tf.keras.layers.Dense(
                64, activation="relu", name="fat_hidden"
            )
            fat_out_l = tf.keras.layers.Dense(1, name="fat_out")
            with tf.compat.v1.variable_scope("fat_repr"):
                f_tok = tf.concat(
                    [k, tf.reshape(tf.math.log1p(pre), [-1, T, R * M]), time_feat], -1
                )
                e_fat = self._target_mha(target, f_tok, self.iterator.mask, None)
            fat_in = [e_fat, tf.reshape(tf.math.log1p(Phi), [-1, R * M])]
            fat_logit = fat_out_l(fat_hidden_l(tf.concat(fat_in, -1)))
            self.dp_rho, self.dp_k = (rho, k)
            self.dp_hab_pre, self.dp_Phi, self.dp_intensity = (pre, Phi, intensity)
            self.dp_fat_logit = fat_logit
        return (pref_input, fat_logit)

    def _fcn_views(self, xs, scope):


        hp = self.hparams
        pre = f"{self.sequential_scope.name}/{scope}/nn_part/"
        gv = {
            v.name[len(pre) :]: v
            for v in tf.compat.v1.global_variables()
            if v.name.startswith(pre)
        }
        bns = sorted(
            {n.split("/")[0] for n in gv if n.startswith("batch_normalization")},
            key=lambda t: (len(t), t),
        )
        hs = list(xs)
        for i in range(len(hp.layer_sizes)):
            hs = [
                tf.tensordot(h, gv[f"w_nn_layer{i}:0"], axes=1) + gv[f"b_nn_layer{i}:0"]
                for h in hs
            ]
            bn = bns[i]
            mu_b, var_b = tf.nn.moments(hs[0], axes=[0])
            train = tf.cast(self.is_train_stage, tf.float32)
            mu = train * mu_b + (1 - train) * tf.stop_gradient(
                gv[f"{bn}/moving_mean:0"]
            )
            var = train * var_b + (1 - train) * tf.stop_gradient(
                gv[f"{bn}/moving_variance:0"]
            )
            hs = [
                (h - mu) * tf.math.rsqrt(var + 0.0001) * gv[f"{bn}/gamma:0"]
                + gv[f"{bn}/beta:0"]
                for h in hs
            ]
            hs = [tf.nn.relu(h) for h in hs]
        return [
            tf.tensordot(h, gv["w_nn_output:0"], axes=1) + gv["b_nn_output:0"]
            for h in hs
        ]

    def _tscan(self, mask, tts, gap, time_feat, item_h=None, cate_h=None):
        """DIN matching and selective scan; readout is [log1p(state), mean match]."""
        hp = self.hparams
        C = hp.dp_scan_heads
        D = hp.dp_scan_dim
        item_h = self.item_history_embedding if item_h is None else item_h
        cate_h = self.cate_history_embedding if cate_h is None else cate_h
        if not hasattr(self, "_tscan_layers"):
            self._tscan_layers = {
                "kern_hid": tf.keras.layers.Dense(
                    32, activation="relu", name="scan_kern_hid"
                ),
                "kern_out": tf.keras.layers.Dense(C, name="scan_kern_out"),
                "a": tf.keras.layers.Dense(
                    D,
                    bias_initializer=tf.constant_initializer(np.linspace(0.0, 5.0, D)),
                    name="scan_keep",
                ),
                "b": tf.keras.layers.Dense(D, name="scan_write"),
            }
        ly = self._tscan_layers
        with tf.compat.v1.variable_scope("tscan", reuse=tf.compat.v1.AUTO_REUSE):
            hh = tf.concat([item_h, cate_h], -1)
            tt = tf.tile(
                self.target_item_embedding[:, None, :], [1, tf.shape(mask)[1], 1]
            )
            m = tf.sigmoid(
                ly["kern_out"](
                    ly["kern_hid"](tf.concat([hh, tt, hh * tt, hh - tt], -1))
                )
            )
            m = m * mask[..., None]
            x = tf.concat([m, time_feat], -1)
            la = tf.math.log_sigmoid(ly["a"](x)) * mask[..., None]
            b = tf.nn.softplus(ly["b"](x)) * mask[..., None]
            suffix = tf.cumsum(la, axis=1, exclusive=True, reverse=True)
            r = tf.reduce_sum(b * tf.exp(suffix), 1)
            n = tf.reduce_sum(mask, 1, keepdims=True)
            m_mean = tf.reduce_sum(m, 1) / (n + 1e-08)
            self.dp_scan_m, self.dp_scan_r = (m, r)
            return tf.concat([tf.math.log1p(r), m_mean], -1)

    def _tscan_aug_inputs(self, mask, tts):


        hp = self.hparams
        nmin, nmax = (hp.dp_scan_aug_nmin, hp.dp_scan_aug_nmax)
        B = tf.shape(mask)[0]
        T = tf.shape(mask)[1]
        cates, items = (self.iterator.cates, self.iterator.items)
        same = tf.logical_and(
            tf.equal(cates[:, None], cates[None, :]),
            tf.not_equal(items[:, None], items[None, :]),
        )
        score = tf.where(
            same[:, None, :], tf.random.uniform([B, nmax, B]), -tf.ones([B, nmax, B])
        )
        donor = tf.argmax(score, -1, output_type=tf.int32)
        donor_emb = tf.gather(self.item_embedding, donor)
        seq_len = tf.reduce_sum(mask, 1)
        n = tf.cast(tf.random.uniform([B], nmin, nmax + 1, dtype=tf.int32), tf.float32)
        n = tf.minimum(n, seq_len)
        pos = tf.cast(tf.range(T), tf.float32)[None, :]
        inj = tf.cast(pos >= (seq_len - n)[:, None], tf.float32) * mask
        slot = tf.cast(
            tf.clip_by_value(seq_len[:, None] - 1.0 - pos, 0.0, nmax - 1.0), tf.int32
        )
        item_a = tf.where(
            inj[..., None] > 0,
            tf.gather(donor_emb, slot, axis=1, batch_dims=1),
            self.item_history_embedding,
        )
        target_cate_seq = tf.tile(self.cate_embedding[:, None, :], [1, T, 1])
        cate_a = tf.where(
            inj[..., None] > 0,
            target_cate_seq,
            self.cate_history_embedding,
        )
        # Temporal augmentation: disperse the sampled same-category items evenly
        # across the historical sequence while preserving the relative order of
        # the remaining historical items and all historical timestamps.
        seq_len_i = tf.cast(seq_len, tf.int32)
        n_i = tf.cast(n, tf.int32)
        pos_i = tf.range(T, dtype=tf.int32)[None, :]
        len_safe = tf.maximum(seq_len_i, 1)[:, None]
        cum_cur = tf.math.floordiv((pos_i + 1) * n_i[:, None], len_safe)
        cum_prev = tf.math.floordiv(pos_i * n_i[:, None], len_safe)
        disp = tf.logical_and(cum_cur > cum_prev, mask > 0)
        disp_slot = tf.clip_by_value(n_i[:, None] - cum_cur, 0, nmax - 1)
        orig_idx = tf.clip_by_value(pos_i - cum_cur, 0, T - 1)
        item_r = tf.where(
            disp[..., None],
            tf.gather(donor_emb, disp_slot, axis=1, batch_dims=1),
            tf.gather(self.item_history_embedding, orig_idx, axis=1, batch_dims=1),
        )
        item_r = tf.where(mask[..., None] > 0, item_r, self.item_history_embedding)
        cate_r = tf.where(
            disp[..., None],
            target_cate_seq,
            tf.gather(self.cate_history_embedding, orig_idx, axis=1, batch_dims=1),
        )
        cate_r = tf.where(mask[..., None] > 0, cate_r, self.cate_history_embedding)
        self.dp_scan_elig = tf.cast(
            tf.logical_and(tf.reduce_any(same, 1), seq_len > 0), tf.float32
        )
        delta = tf.exp(tf.random.uniform([B], math.log(3600.0), math.log(86400.0)))
        tts_r = tts + delta[:, None] * mask
        return (item_a, cate_a, item_r, cate_r, tts_r, delta, self.dp_scan_elig)

    def _tscan_aug_views(self, mask, tts, gap):
        """Paired semantic-augmentation (SA) and temporal-augmentation (TA) views."""
        item_a, cate_a, item_r, cate_r, tts_r, _, _ = self._tscan_aug_inputs(mask, tts)
        tfeat = (
            lambda t: tf.stack([tf.math.log1p(t / 60.0), tf.math.log1p(gap / 60.0)], -1)
            / 5.0
        )
        views = [self._tscan(mask, tts, gap, tfeat(tts), item_a, cate_a)]
        views.append(self._tscan(mask, tts_r, gap, tfeat(tts_r), item_r, cate_r))
        return views

    def _target_mha(self, target, history, mask, bias, layers=None):
        """Target-conditioned multi-head attention."""
        H, dh = (self.hparams.att_heads, self.hparams.head_dim)
        T = tf.shape(history)[1]
        layers = {
            nm: tf.keras.layers.Dense(H * dh, name=nm)
            for nm in ("q_proj", "k_proj", "v_proj")
        }
        q = tf.reshape(layers["q_proj"](target), [-1, H, dh])
        kk = tf.reshape(layers["k_proj"](history), [-1, T, H, dh])
        vv = tf.reshape(layers["v_proj"](history), [-1, T, H, dh])
        scores = tf.einsum("bkh,btkh->bkt", q, kk) / math.sqrt(dh)
        if bias is not None:
            scores = scores + bias
        m = tf.tile(tf.expand_dims(mask, 1), [1, H, 1])
        scores = tf.where(tf.equal(m, 0), tf.ones_like(scores) * (-(2**32) + 1), scores)
        attn = tf.nn.softmax(scores, -1)
        return tf.reshape(tf.einsum("bkt,btkh->bkh", attn, vv), [-1, H * dh])
