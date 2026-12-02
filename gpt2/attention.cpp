#include "attention.h"
#include "global.h"
#include <Eigen/Core>
#include <cassert>
#include <cstddef>

Attention::THc Attention::CausalScaledDotAttention(int b, int h, const Matf &qq, const Matf &kk, const Matf &vv) {
	size_t seq_len = vv.rows();
	size_t head_channels = vv.cols();
	float scale = 1.f / std::sqrt(head_channels);
	Matf output = Matf(seq_len, head_channels);

	// before
	// for (int t = 0; t < seq_len; ++t) {
	// 	float maxval = -100000.0f;
	// 	for (int t1 = 0; t1 <= t; ++t1) {
	// 		float val = qq.row(t).dot(kk.row(t1)) * scale;
	// 		pre_att[b][h](t, t1) = val;
	// 		maxval = std::max(maxval, val);
	// 	}
	//
	// 	Vecf exp = (pre_att[b][h].row(t).segment(0, t + 1).array() - maxval).exp();
	// 	float expsum_inv = exp.sum();
	// 	expsum_inv = expsum_inv == 0.0f ? 0.0f : 1.0f / expsum_inv;
	// 	att[b][h].row(t).segment(0, t + 1) = exp.segment(0, t + 1) * expsum_inv;
	// 	for (int t1 = t + 1; t1 < seq_len; ++t1) {
	// 		att[b][h](t, t1) = 0.0f;
	// 	}
	//
	// 	for (int t1 = 0; t1 <= t; ++t1) {
	// 		output.row(t) += att[b][h](t, t1) * vv.row(t1);
	// 	}
	// }
	//

	// optim
	pre_att[b][h].triangularView<Eigen::Lower>() = qq * kk.transpose() * scale;

	for (int t = 0; t < seq_len; ++t) {
		auto tmp_pre_att = pre_att[b][h].row(t).segment(0, t + 1);
		auto tmp_att = att[b][h].row(t).segment(0, t + 1);
		float maxval = tmp_pre_att.maxCoeff();
		Vecf exp = (tmp_pre_att.array() - maxval).exp();
		float expsum_inv = exp.sum();
		expsum_inv = expsum_inv == 0.0f ? 0.0f : 1.0f / expsum_inv;
		tmp_att = exp.segment(0, t + 1) * expsum_inv;
		att[b][h].row(t).segment(t + 1, seq_len - t - 1).setZero();
	}
	output = att[b][h].triangularView<Eigen::Lower>() * vv;

	return output;
}



// #include <fstream>
// std::ofstream cpu_log{"attention_log.txt",std::ios::out | std::ios::trunc};
void Attention::CausalScaledDotAttentionBackward(VecBT3C &d_inputs, const VecBTC &d_outputs, int b, int h, const Matf &qq, const Matf &kk, const Matf &vv) {
	size_t seq_len = vv.rows();
	size_t head_channels = vv.cols();
	float scale = 1.f / std::sqrt(head_channels);
	size_t channels_3 = d_inputs.front().cols();
	assert(channels_3 % 3 == 0);
	size_t channels = channels_3 / 3;

	using Eigen::Ref;

	const Matf &d_output = d_outputs[b].block(0, h * head_channels, seq_len, head_channels);

	Ref<Matf> d_qq = d_inputs[b].block(0, 0, seq_len, channels).block(0, h * head_channels, seq_len, head_channels);
	Ref<Matf> d_kk = d_inputs[b].block(0, channels, seq_len, channels).block(0, h * head_channels, seq_len, head_channels);
	Ref<Matf> d_vv = d_inputs[b].block(0, 2 * channels, seq_len, channels).block(0, h * head_channels, seq_len, head_channels);

	const Matf &att_bh = att[b][h];
	const Matf &pre_att_bh = pre_att[b][h];

	//optim1

	Matf d_att = Matf(seq_len, seq_len);

	d_att = d_output * vv.transpose();

	// cpu_log << "d_att:" << std::endl;
	// cpu_log << d_att << std::endl;


	// cpu_log << "att_bh:" << std::endl;
	// cpu_log << att_bh << std::endl;

	Vecf s = d_att.cwiseProduct(att_bh).rowwise().sum();

	// cpu_log << "s" << std::endl;
	// cpu_log << s << std::endl;


	// d_pre(t,t2) = att(t,t2) · (d_att(t,t2) − s_t)
	Matf d_pre_att = d_att;
	d_pre_att.colwise() -= s;                 // 第 t 行整体减 s_t
	d_pre_att.array() *= att_bh.array();      // 逐元素乘 att(t,t2)

	d_vv = att_bh.triangularView<Eigen::Lower>().transpose() * d_output;

	d_qq = d_pre_att.triangularView<Eigen::Lower>() * kk * scale;

	d_kk = d_pre_att.triangularView<Eigen::Lower>().transpose() * qq *scale ;


	// cpu_log << "----d_att-----" << std::endl;
	// cpu_log << d_att << std::endl;
	// cpu_log << "----d_preatt-----" << std::endl;
	// cpu_log << d_pre_att << std::endl;
	// cpu_log << "----d_qq-----" << std::endl;
	// cpu_log << d_qq << std::endl;
	// cpu_log << "----d_kk-----" << std::endl;
	// cpu_log << d_kk << std::endl;
	// cpu_log << "----d_vv-----" << std::endl;
	// cpu_log << d_vv << std::endl;

}


VecBTC Attention::Forward(const VecBTC &inputs) {
	size_t batchs = inputs.size();
	size_t seq_len = inputs.front().rows();
	size_t channels_3 = inputs.front().cols();
	assert(channels_3 % 3 == 0);
	size_t channels = channels_3 / 3;
	VecBTC output(batchs, Matf(seq_len, channels));
	size_t num_heads = att.front().size();

	assert(channels % num_heads == 0);
	//it's q's dimensions each attention head that is same as k,v;
	size_t head_channels = channels / num_heads;

	for (int b = 0; b < batchs; ++b) {
		//it's Q part
		const Matf &qQ = inputs[b].block(0, 0, seq_len, channels);
		const Matf &kK = inputs[b].block(0, channels, seq_len, channels);
		const Matf &vV = inputs[b].block(0, 2 * channels, seq_len, channels);
		for (int h = 0; h < num_heads; ++h) {
			const Matf &qq = qQ.block(0, h * head_channels, seq_len, head_channels);
			const Matf &kk = kK.block(0, h * head_channels, seq_len, head_channels);
			const Matf &vv = vV.block(0, h * head_channels, seq_len, head_channels);
			output[b].block(0, h * head_channels, seq_len, head_channels) = CausalScaledDotAttention(b, h, qq, kk, vv);
		}
	}

	return output;
}

VecBTC Attention::Backward(const VecBTC &d_outputs, const VecBTC &inputs) {
	auto [B, T, C3] = GetShape(inputs);
	assert(C3 % 3 == 0);
	size_t C = C3 / 3;
	size_t num_heads = att.front().size();
	size_t head_dim = C / num_heads;
	VecBTC d_inputs = makeZero(B, T, C3);
	for (int b = 0; b < B; ++b) {
		//it's Q part
		const Matf &qQ = inputs[b].block(0, 0, T, C);
		const Matf &kK = inputs[b].block(0, C, T, C);
		const Matf &vV = inputs[b].block(0, 2 * C, T, C);

		for (int h = 0; h < num_heads; ++h) {
			const Matf &qq = qQ.block(0, h * head_dim, T, head_dim);
			const Matf &kk = kK.block(0, h * head_dim, T, head_dim);
			const Matf &vv = vV.block(0, h * head_dim, T, head_dim);
			const Matf &d_output = d_outputs[b].block(0, h * head_dim, T, head_dim);
			CausalScaledDotAttentionBackward(d_inputs, d_outputs, b, h, qq, kk, vv);
		}
	}
	return d_inputs;
}
