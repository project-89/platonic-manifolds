import Init

namespace GeometryOfNumber

def boxValue (x : Nat × Nat × Nat × Nat) : Nat :=
  2^x.1 * 3^x.2.1 * 5^x.2.2.1 * 7^x.2.2.2

/-- Every nonunit partner in the box occurs once. A square contributes twice. -/
def boxSlots (x : Nat × Nat × Nat × Nat) (cap : Nat) : Nat :=
  let axis := [0, 1, 2]
  (axis.map fun i =>
    (axis.map fun j =>
      (axis.map fun k =>
        (axis.map fun l =>
          let y := (i,j,k,l)
          if 0 < i+j+k+l ∧ x.1+i ≤ 2 ∧ x.2.1+j ≤ 2 ∧
              x.2.2.1+k ≤ 2 ∧ x.2.2.2+l ≤ 2 ∧ boxValue x * boxValue y ≤ cap then
            if y = x then 2 else 1
          else 0).sum).sum).sum).sum

/-- Permuting the four prime exponents can reverse the slot ordering. -/
theorem box_reversal :
    let a := (1,0,2,0)
    let b := (0,2,0,1)
    (a.2.1,a.2.2.1,a.2.2.2,a.1) = b ∧
    boxValue a = 50 ∧ boxValue b = 63 ∧
    boxSlots a 1764 = 8 ∧ boxSlots b 1764 = 9 := by
  decide +kernel

end GeometryOfNumber
