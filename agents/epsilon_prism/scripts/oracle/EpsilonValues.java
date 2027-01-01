// SPDX-License-Identifier: GPL-3.0-or-later
package com.epsilon.prism.inference;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Epsilon v4.0's own action values (CPU, float32) of every {@code stride}-th decision of an {@code oracle_dump} file, for
 * {@code compare_values.py}. Big endian: number of the decision, its actions, the chosen one, the values.
 *
 * <pre>EpsilonValues model-directory dump.bin values.bin stride</pre>
 */
public final class EpsilonValues {
  public static void main(String[] args) throws Exception {
    ByteBuffer dump;
    try (var channel = FileChannel.open(Path.of(args[1]))) {
      dump = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()).order(ByteOrder.LITTLE_ENDIAN);
    }
    int stride = Integer.parseInt(args[3]), number = 0, written = 0;
    var options = new PolicyOptions("cpu", Precision.FLOAT32, 8, Kernels.EAGER);
    try (var policy = PrismPolicy.open(Path.of(args[0]), Variant.TENHOU_4P, options, null);
        var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(args[2]))))) {
      var observation = new Observation(Variant.TENHOU_4P);
      while (dump.hasRemaining()) {
        dump.position(dump.position() + 12);
        int codes = dump.getInt();
        boolean single = dump.getInt() == 1;
        dump.position(dump.position() + 4 * codes);
        if (single) continue;
        long[] record = new long[dump.getInt()];
        for (int w = 0; w < record.length; w++) record[w] = dump.getLong();
        int bytes = dump.getInt();
        dump.position(dump.position() + bytes);
        if (number++ % stride != 0) continue;
        var evaluation = policy.evaluate(observation.bind(record, 0));
        out.writeInt(number - 1);
        out.writeInt(evaluation.values().length);
        out.writeInt(evaluation.greedy());
        for (float value : evaluation.values()) out.writeFloat(value);
        written++;
      }
    }
    System.out.println(written + " of " + number + " decisions evaluated");
  }
}
