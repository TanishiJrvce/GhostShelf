"""Explicit posted-menu input for the declared basic synthetic scenarios."""


def scenario_menus(scenario):
    result=[]
    for item in scenario.items:
        product=[]
        for price in item.prices:
            if item.schedule=='pack':
                product.append(dict(model='pack',packs=[dict(quantity=q,cost=price*cost) for q,cost in item.packs]))
            elif item.schedule in ('all_units','incremental'):
                product.append(dict(model=item.schedule,base_price=price,breaks=[item.breakpoint],discounts=[price*item.discount_fraction]))
            elif item.schedule in ('flat','case'):
                product.append(dict(model='flat',base_price=price,breaks=[],discounts=[]))
            else:raise ValueError('Unknown synthetic menu mechanism.')
        result.append(product)
    return result
