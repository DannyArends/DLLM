/** 
 * Authors: Danny Arends
 * License: GPL-v3 (See accompanying file LICENSE.txt or copy at https://www.gnu.org/licenses/gpl-3.0.en.html)
 */
module deletion;

/** Cleanup actions, flushed in reverse order of registration when the queue goes out of scope */
struct DeletionQueue {
  void delegate()[] queue;        /// Cleanup actions in order of registration

  @disable this(this);
  ~this() { flush(); }

  /** Register a cleanup action */
  void add(void delegate() fn) { queue ~= fn; }

  /** Run all cleanup actions, the last registered first */
  void flush() { foreach_reverse(fn; queue) { fn(); } queue = []; }
}

