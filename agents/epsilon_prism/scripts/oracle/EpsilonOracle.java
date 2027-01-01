// SPDX-License-Identifier: GPL-3.0-or-later
package com.epsilon.prism.inference;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.mahjong.client.LiveTable;
import com.epsilon.mahjong.client.riichi.RiichiSession;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.core.AgariOrder;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputGeneration;
import com.epsilon.prism.input.Tokenizer;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Checks the Rust encoder against Epsilon v4.0. Plays the same mjai logs through Epsilon's own table and, at every decision
 * of {@code examples/oracle_dump.rs}, compares the legal moves, the observation record, every input tensor and the certified
 * verdict on a win.
 *
 * <pre>EpsilonOracle dump.bin game.jsonl...</pre>
 */
public final class EpsilonOracle {
  private static final Variant VARIANT = Variant.TENHOU_4P;
  private final int shown = Integer.getInteger("shown", 3);
  private final Map<String, Integer> differences = new TreeMap<>();
  private final InputFormat format = InputFormat.of(VARIANT, InputGeneration.V4);
  private final Tokenizer tokenizer = new Tokenizer(format);
  private final HostBatch batch = HostBatch.direct(format, BatchPlan.Capacity.of(format, 1));
  private final ObservationWriter writer = new ObservationWriter(VARIANT);
  private final ObservationBatch records = new ObservationBatch(VARIANT, 1024);
  private final Observation own = new Observation(VARIANT);
  private final AgariOrder order = new AgariOrder(VARIANT);
  private int decisions, forced, verdicts;

  public static void main(String[] args) throws Exception {
    new EpsilonOracle().run(args);
  }

  private void differs(String what, String where, String detail) {
    if (differences.merge(what, 1, Integer::sum) <= shown) {
      System.out.println(what + " at " + where + ": " + detail);
    }
  }

  private void run(String[] args) throws Exception {
    ByteBuffer dump;
    try (var channel = FileChannel.open(Path.of(args[0]))) {
      dump = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()).order(ByteOrder.LITTLE_ENDIAN);
    }
    Field liveField = RiichiSession.class.getDeclaredField("live");
    liveField.setAccessible(true);
    Method apply = RiichiSession.class.getDeclaredMethod("apply", JsonObject.class);
    apply.setAccessible(true);
    for (int game = 0; game < args.length - 1; game++) {
      List<JsonObject> events = new ArrayList<>();
      for (String line : Files.readAllLines(Path.of(args[game + 1]))) {
        if (!line.isEmpty()) events.add(JsonParser.parseString(line).getAsJsonObject());
      }
      for (int seat = 0; seat < 4; seat++) {
        var session = new RiichiSession(VARIANT, this::capture, false);
        var start = new JsonObject();
        start.addProperty("type", "start_game");
        start.addProperty("id", seat);
        session.handle(start.toString(), 0);
        for (int e = 0; e < events.size(); e++) {
          String type = events.get(e).get("type").getAsString();
          if (type.equals("start_game") || type.equals("end_game") || type.equals("end_kyoku")) continue;
          String where = args[game + 1] + " seat " + seat + " event " + (e + 1);
          boolean failed = false;
          try {
            apply.invoke(session, events.get(e));
          } catch (java.lang.reflect.InvocationTargetException failure) {
            differs("engine error", where, String.valueOf(failure.getCause()));
            failed = true;
          }
          LiveTable live = (LiveTable) liveField.get(session);
          boolean asks = switch (type) {
            case "tsumo", "dahai", "chi", "pon", "ankan", "kakan" -> !failed && live.decisions().size() > 0;
            default -> false;
          };
          boolean here = dump.remaining() >= 12 && dump.getInt(dump.position()) == game
              && dump.getInt(dump.position() + 4) == seat && dump.getInt(dump.position() + 8) == e + 1;
          if (!here) {
            if (asks) differs("decision only in Java", where, events.get(e).toString());
            continue;
          }
          compare(dump, asks ? live : null, where);
        }
      }
    }
    if (dump.hasRemaining()) throw new IllegalStateException(dump.remaining() + " bytes of the dump were not used");
    System.out.println(decisions + " decisions (" + forced + " forced), " + verdicts + " certified wins, differences " + differences);
  }

  private int capture(com.epsilon.mahjong.engine.SeatView view, com.epsilon.mahjong.engine.Decisions decisions, int slot) {
    records.clear();
    own.bind(records, writer.capture(view, decisions, slot, records));
    return 0;
  }

  private void compare(ByteBuffer dump, LiveTable live, String where) {
    dump.position(dump.position() + 12);
    int[] codes = new int[dump.getInt()];
    boolean single = dump.getInt() == 1;
    for (int a = 0; a < codes.length; a++) codes[a] = dump.getInt();
    decisions++;
    long[] record = null;
    ByteBuffer block = null;
    if (!single) {
      record = new long[dump.getInt()];
      for (int w = 0; w < record.length; w++) record[w] = dump.getLong();
      int bytes = dump.getInt();
      block = dump.slice(dump.position(), bytes).order(ByteOrder.LITTLE_ENDIAN);
      dump.position(dump.position() + bytes);
    } else {
      forced++;
    }
    if (live == null) {
      differs("decision only in Rust", where, Arrays.toString(codes));
    } else {
      var legal = live.decisions();
      int[] javaCodes = new int[legal.legalCount(0)];
      for (int a = 0; a < javaCodes.length; a++) javaCodes[a] = legal.legal(0, a);
      if (!Arrays.equals(codes, javaCodes)) {
        differs("legal moves", where, Arrays.toString(codes) + " Java " + Arrays.toString(javaCodes));
      } else if (!single) {
        live.decide(code -> true);
        long[] javaRecord = Arrays.copyOfRange(records.words(), records.start(0), records.start(0) + records.longs(0));
        if (!Arrays.equals(record, javaRecord)) {
          for (String field : fields(record, javaRecord)) differs("observation " + field.substring(0, field.indexOf(':')), where, field);
        }
      }
    }
    if (!single) tensors(record, block, where);
  }

  /** The values that two observation records give for one decision, where they differ. */
  private static List<String> fields(long[] rust, long[] java) {
    var a = new Observation(VARIANT).bind(rust, 0);
    var b = new Observation(VARIANT).bind(java, 0);
    var found = new ArrayList<String>();
    for (Method method : Observation.class.getMethods()) {
      if (method.getDeclaringClass() != Observation.class || method.getReturnType() == void.class
          || method.getReturnType().isArray() || method.getReturnType() == Observation.class) continue;
      int arguments = method.getParameterCount();
      if (arguments > 1 || arguments == 1 && method.getParameterTypes()[0] != int.class) continue;
      for (int i = 0; i < (arguments == 0 ? 1 : 128); i++) {
        Object x = value(method, a, arguments, i), y = value(method, b, arguments, i);
        if (!String.valueOf(x).equals(String.valueOf(y))) found.add(method.getName() + ": [" + i + "] " + x + " Java " + y);
      }
    }
    return found.isEmpty() ? List.of("other: no getter differs") : found;
  }

  private static Object value(Method method, Observation o, int arguments, int i) {
    try {
      return arguments == 0 ? method.invoke(o) : method.invoke(o, i);
    } catch (ReflectiveOperationException | RuntimeException outside) {
      return null;
    }
  }

  private void tensors(long[] record, ByteBuffer block, String where) {
    Observation o = own.bind(record, 0);
    batch.plan().clear();
    if (batch.plan().add(o) < 0) throw new IllegalStateException("row does not fit");
    batch.plan().seal();
    tokenizer.write(o, batch, 0);
    int transitions = block.getInt(4), actions = block.getInt(8), events = block.getInt(12);
    BatchPlan plan = batch.plan();
    if (transitions != plan.count(Axis.TRANSITION) || actions != plan.count(Axis.ACTION) || events != plan.count(Axis.EVENT)) {
      differs("size", where, transitions + "," + actions + "," + events);
      return;
    }
    int at = 4 * (4 + 15);
    for (Tensor tensor : Tensor.values()) {
      int row = format.width(tensor) * tensor.element().bytes();
      int size = plan.count(tensor.axis()) * row;
      for (int b = 0; b < size; b++) {
        byte rust = block.get(at + b), java = batch.blob().get(plan.offset(tensor) + b);
        if (rust != java) {
          differs(tensor.name(), where, "row " + b / row + " column " + b % row / tensor.element().bytes() + ": " + rust + " Java " + java);
          break;
        }
      }
      at += size;
    }
    at += 4 * actions;
    var verdict = order.of(o);
    for (int a = 0; a < actions; a++) {
      float expected = a != verdict.win() ? 0 : verdict.verdict() == AgariOrder.Verdict.BEST ? 1 : -1;
      if (expected != 0) verdicts++;
      float rust = block.getFloat(at + 4 * a);
      if (rust != expected) differs("verdict", where, "action " + a + ": " + rust + " Java " + expected);
    }
  }
}
